#!/usr/bin/env python3
"""Aggregate 8-row Two-Room diagnostic results into tables and Shapley decompositions."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = (1, 2, 3, 4, 5, 6, 7, 8)
MODEL_FREE_ROWS = (4, 8)

SPEC = {
    1: ('LeWM', 'latent', 'CEM'),
    2: ('simulator', 'latent', 'CEM'),
    3: ('LeWM', 'exact', 'CEM'),
    4: ('simulator', 'exact', 'CEM'),
    5: ('LeWM', 'latent', 'enumeration'),
    6: ('simulator', 'latent', 'enumeration'),
    7: ('LeWM', 'exact', 'enumeration'),
    8: ('simulator', 'exact', 'enumeration'),
}

ROW_LABELS = {
    1: 'None (base LeWM)',
    2: 'Model',
    3: 'Cost',
    4: 'Model + Cost',
    5: 'Search',
    6: 'Model + Search',
    7: 'Cost + Search',
    8: 'All (oracle)',
}

SHAPLEY = {
    'model': ((2, 1, 1 / 3), (4, 3, 1 / 6), (6, 5, 1 / 6), (8, 7, 1 / 3)),
    'cost': ((3, 1, 1 / 3), (4, 2, 1 / 6), (7, 5, 1 / 6), (8, 6, 1 / 3)),
    'search': ((5, 1, 1 / 3), (6, 2, 1 / 6), (7, 3, 1 / 6), (8, 4, 1 / 3)),
}

CONDITIONAL = {
    'cost_given_cem_lewm': (3, 1),
    'cost_given_cem_sim': (4, 2),
    'cost_given_enum_lewm': (7, 5),
    'cost_given_enum_sim': (8, 6),
    'search_given_latent_lewm': (5, 1),
    'search_given_latent_sim': (6, 2),
    'search_given_exact_lewm': (7, 3),
    'search_given_exact_sim': (8, 4),
}

T975 = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    11: 2.2010,
    12: 2.1788,
    13: 2.1604,
    14: 2.1448,
    15: 2.1314,
}


def student_ci(vals: list[float | None]) -> dict:
    """Compute mean and 95% Student-t CI half-width across seeds."""
    arr = np.asarray(
        [
            x
            for x in vals
            if x is not None and not (isinstance(x, float) and math.isnan(x))
        ],
        dtype=np.float64,
    )
    n = len(arr)
    if n == 0:
        return {'mean': None, 'half': None, 'n': 0, 'sd': None}
    mean = float(arr.mean())
    if n == 1:
        return {'mean': mean, 'half': None, 'n': 1, 'sd': None}
    sd = float(arr.std(ddof=1))
    t = T975.get(n - 1, 1.96)
    return {
        'mean': mean,
        'half': float(t * sd / math.sqrt(n)),
        'n': n,
        'sd': sd,
    }


def _seed_from_dir(root: Path) -> int:
    m = re.search(r'(\d+)$', root.name)
    if not m:
        raise ValueError(
            f'Cannot infer seed index from directory name: {root.name}'
        )
    return int(m.group(1))


def _find_episodes(base: Path, row: int) -> Path | None:
    """Locate episodes.parquet for `row` across eval.py and campaign layouts."""
    direct = (
        base / f'row{row}' / 'episodes.parquet',
        base / f'row_{row}' / 'episodes.parquet',
        base / 'runs' / 'R' / f'row{row}' / 'episodes.parquet',
        base / 'runs' / 'SH' / f'row{row}' / 'episodes.parquet',
    )
    for path in direct:
        if path.exists():
            return path
    runs_dir = base / 'runs'
    if runs_dir.is_dir():
        for pattern in (
            f'r{row}_*/episodes.parquet',
            f'*/r{row}_*/episodes.parquet',
            f'*/row{row}/episodes.parquet',
        ):
            matches = sorted(runs_dir.glob(pattern))
            if matches:
                return matches[0]
    return None


def collect_per_seed(
    roots: list[Path], shared_root: Path | None, ks: list[int]
) -> pd.DataFrame:
    """Read episode logs from per-seed result directories into a flat DataFrame."""
    records = []
    for root in roots:
        seed = _seed_from_dir(root)
        for row in ROWS:
            base = (
                shared_root
                if (shared_root and row in MODEL_FREE_ROWS)
                else root
            )
            ep_path = _find_episodes(base, row)
            if ep_path is None:
                continue
            df = pd.read_parquet(ep_path)
            df = df[df['k'].isin(ks)]
            for k, grp in df.groupby('k'):
                records.append(
                    {
                        'seed': seed,
                        'row': row,
                        'k': int(k),
                        'n': len(grp),
                        'solved': int(grp['solved'].sum()),
                        'success_pct': float(100.0 * grp['solved'].mean()),
                        'model_free': row in MODEL_FREE_ROWS,
                    }
                )
    if not records:
        raise ValueError(
            f'No episode logs found under roots={roots} (shared_root={shared_root}) for ks={ks}'
        )
    return (
        pd.DataFrame(records)
        .sort_values(['seed', 'row', 'k'])
        .reset_index(drop=True)
    )


def _normalize_search(search: str) -> str:
    norm = str(search).strip().lower()
    if norm not in ('cem', 'pgd'):
        raise ValueError(
            f"Unsupported search method: {search!r} (expected 'cem' or 'pgd')"
        )
    return norm


def build_spec(search: str = 'cem') -> dict[int, tuple[str, str, str]]:
    """Build 8-row protocol specification for CEM or PGD base search."""
    label = 'PGD' if _normalize_search(search) == 'pgd' else 'CEM'
    return {
        1: ('LeWM', 'latent', label),
        2: ('simulator', 'latent', label),
        3: ('LeWM', 'exact', label),
        4: ('simulator', 'exact', label),
        5: ('LeWM', 'latent', 'enumeration'),
        6: ('simulator', 'latent', 'enumeration'),
        7: ('LeWM', 'exact', 'enumeration'),
        8: ('simulator', 'exact', 'enumeration'),
    }


def build_conditional(search: str = 'cem') -> dict[str, tuple[int, int]]:
    """Build conditional effect row pairs for CEM or PGD base search."""
    tag = _normalize_search(search)
    return {
        f'cost_given_{tag}_lewm': (3, 1),
        f'cost_given_{tag}_sim': (4, 2),
        'cost_given_enum_lewm': (7, 5),
        'cost_given_enum_sim': (8, 6),
        'search_given_latent_lewm': (5, 1),
        'search_given_latent_sim': (6, 2),
        'search_given_exact_lewm': (7, 3),
        'search_given_exact_sim': (8, 4),
    }


def _collect_row_metadata(
    roots: list[Path], shared_root: Path | None
) -> tuple[str | None, dict[str, dict[str, dict[str, int]]]]:
    """Inspect row summary.json files to detect search method and fallback counts."""
    detected_searches: set[str] = set()
    fallbacks_by_seed: dict[str, dict[str, dict[str, int]]] = {}
    for root in roots:
        seed = _seed_from_dir(root)
        seed_key = str(seed)
        for row in ROWS:
            base = (
                shared_root
                if (shared_root and row in MODEL_FREE_ROWS)
                else root
            )
            ep_path = _find_episodes(base, row)
            if ep_path is None:
                continue
            summary_path = ep_path.parent / 'summary.json'
            if not summary_path.is_file():
                continue
            data = json.loads(summary_path.read_text())
            if not isinstance(data, dict):
                continue
            raw_search = data.get('search')
            if isinstance(raw_search, str) and raw_search.strip().lower() in (
                'cem',
                'pgd',
            ):
                detected_searches.add(raw_search.strip().lower())
            if row in (5, 7) and (
                'cem_fallbacks' in data or 'pgd_fallbacks' in data
            ):
                fallbacks_by_seed.setdefault(seed_key, {})[str(row)] = {
                    'cem_fallbacks': int(data.get('cem_fallbacks', 0)),
                    'pgd_fallbacks': int(data.get('pgd_fallbacks', 0)),
                }
    if len(detected_searches) > 1:
        raise ValueError(
            f'Mixed search methods found in summary.json files: {sorted(detected_searches)}'
        )
    detected = next(iter(detected_searches), None)
    return detected, fallbacks_by_seed


def summarize_table(
    per_seed: pd.DataFrame,
    ks: list[int],
    search: str = 'cem',
    preflight: dict | None = None,
    fallbacks_by_seed: dict[str, dict[str, dict[str, int]]] | None = None,
) -> dict:
    """Compute 8-row means/CIs, Shapley contributions, and conditional effects."""
    search_norm = _normalize_search(search)
    search_label = 'PGD' if search_norm == 'pgd' else 'CEM'
    spec_map = build_spec(search_norm)
    cond_map = build_conditional(search_norm)

    seeds = sorted(int(s) for s in per_seed['seed'].unique())
    lookup = {
        (int(r.seed), int(r.row), int(r.k)): float(r.success_pct)
        for r in per_seed.itertuples(index=False)
    }

    main_table = {}
    for row in ROWS:
        main_table[str(row)] = {}
        for k in ks:
            vals = [lookup.get((s, row, k)) for s in seeds]
            if row in MODEL_FREE_ROWS:
                first = next((v for v in vals if v is not None), None)
                main_table[str(row)][str(k)] = {
                    'mean': first,
                    'half': None,
                    'n': 1,
                }
            else:
                main_table[str(row)][str(k)] = student_ci(vals)

    shapley = {}
    for comp, terms in SHAPLEY.items():
        shapley[comp] = {}
        for k in ks:
            vals = []
            for s in seeds:
                terms_val = [
                    w * (lookup[(s, hi, k)] - lookup[(s, lo, k)])
                    for hi, lo, w in terms
                    if (s, hi, k) in lookup and (s, lo, k) in lookup
                ]
                if len(terms_val) == len(terms):
                    vals.append(sum(terms_val))
            shapley[comp][str(k)] = student_ci(vals)

    conditional = {}
    for name, (hi, lo) in cond_map.items():
        conditional[name] = {}
        for k in ks:
            vals = [
                lookup[(s, hi, k)] - lookup[(s, lo, k)]
                for s in seeds
                if (s, hi, k) in lookup and (s, lo, k) in lookup
            ]
            conditional[name][str(k)] = {**student_ci(vals), 'rows': [hi, lo]}

    gap = {
        str(k): student_ci(
            [
                lookup[(s, 8, k)] - lookup[(s, 1, k)]
                for s in seeds
                if (s, 1, k) in lookup and (s, 8, k) in lookup
            ]
        )
        for k in ks
    }

    result = {
        'search': search_label,
        'seeds': seeds,
        'n_seeds': len(seeds),
        'ks': ks,
        'spec': {
            str(r): {'model': m, 'cost': c, 'search': s}
            for r, (m, c, s) in spec_map.items()
        },
        'main_table_success_pct': main_table,
        'contributions_pp': shapley,
        'conditional_effects_pp': conditional,
        'gap_row8_minus_row1_pp': gap,
    }
    if fallbacks_by_seed:
        result['fallbacks_by_seed'] = fallbacks_by_seed
    if preflight is not None:
        result['preflight'] = preflight
    return result


def format_markdown(summary: dict) -> str:
    """Format the 8-row success table as clean Markdown."""
    ks = summary['ks']
    header = (
        '| Row | Oracle Replaced | ' + ' | '.join(f'k={k}' for k in ks) + ' |'
    )
    sep = '|:---:|:---|' + ':---:|' * len(ks)
    lines = [header, sep]
    for row in ROWS:
        cells = []
        for k in ks:
            cell = summary['main_table_success_pct'][str(row)][str(k)]
            if cell['mean'] is None:
                cells.append('-')
            elif cell['half'] is None:
                cells.append(f'{cell["mean"]:.1f}')
            else:
                cells.append(f'{cell["mean"]:.1f} +/- {cell["half"]:.1f}')
        lines.append(
            f'| {row} | {ROW_LABELS[row]} | ' + ' | '.join(cells) + ' |'
        )
    lines.append('')
    lines.append(
        f'Success rate in %, mean across {summary["n_seeds"]} seeds +/- 95% Student CI. '
        'Rows 4 and 8 are model-free and evaluated once.'
    )
    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Aggregate Two-Room 8-row diagnostic results.'
    )
    parser.add_argument(
        '--per-seed-csv',
        type=Path,
        default=None,
        help='Existing per_seed.csv to summarize',
    )
    parser.add_argument(
        '--roots',
        nargs='*',
        type=Path,
        default=[],
        help='Per-seed evaluation directories',
    )
    parser.add_argument(
        '--shared-root',
        type=Path,
        default=None,
        help='Shared directory for rows 4 and 8',
    )
    parser.add_argument(
        '--ks', default='25,50,100,200', help='Comma-separated horizon offsets'
    )
    parser.add_argument(
        '--search',
        choices=('auto', 'cem', 'pgd'),
        default='auto',
        help='Base search method label (auto-detected from summary.json, defaults to cem)',
    )
    parser.add_argument(
        '--preflight-json',
        type=Path,
        default=None,
        help='Optional preflight verification JSON to embed in numbers.json',
    )
    parser.add_argument(
        '--out-dir', type=Path, required=True, help='Output directory'
    )
    args = parser.parse_args(argv)

    ks = [int(x) for x in args.ks.split(',') if x.strip()]
    detected_search: str | None = None
    fallbacks_by_seed: dict[str, dict[str, dict[str, int]]] = {}
    if args.per_seed_csv is not None:
        per_seed = pd.read_csv(args.per_seed_csv)
    elif args.roots:
        per_seed = collect_per_seed(args.roots, args.shared_root, ks)
        detected_search, fallbacks_by_seed = _collect_row_metadata(
            args.roots, args.shared_root
        )
    else:
        parser.error('Provide either --per-seed-csv or --roots.')

    if args.search == 'auto':
        resolved_search = detected_search or 'cem'
    else:
        resolved_search = args.search

    preflight_data = None
    if args.preflight_json is not None:
        preflight_data = json.loads(args.preflight_json.read_text())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.out_dir / 'per_seed.csv', index=False)
    summary = summarize_table(
        per_seed,
        ks,
        search=resolved_search,
        preflight=preflight_data,
        fallbacks_by_seed=fallbacks_by_seed or None,
    )
    (args.out_dir / 'numbers.json').write_text(
        json.dumps(summary, indent=2) + '\n'
    )
    (args.out_dir / 'main_table.md').write_text(format_markdown(summary))
    print(f'Wrote summary for {summary["n_seeds"]} seeds to {args.out_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
