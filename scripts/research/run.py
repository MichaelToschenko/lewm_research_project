#!/usr/bin/env python3
"""Unified experiment runner with automatic manifest logging and optional lab sync."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(args: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(
        ['git', *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout.strip()


def _repo_state(repo: Path) -> tuple[dict, str]:
    _, sha = _git(['rev-parse', 'HEAD'], repo)
    _, branch = _git(['rev-parse', '--abbrev-ref', 'HEAD'], repo)
    _, status = _git(['status', '--porcelain'], repo)
    lines = [ln for ln in status.splitlines() if ln.strip()]
    untracked = [ln[3:] for ln in lines if ln.startswith('?? ')]
    dirty = bool(lines)
    _, patch = _git(['diff', 'HEAD'], repo) if dirty else (0, '')
    state = {
        'git_sha': sha,
        'git_branch': branch,
        'dirty': dirty,
        'untracked': untracked,
    }
    return state, patch


def _resolve_lab_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_dir = os.environ.get('LEWM_LAB_DIR')
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    sibling = REPO_ROOT.parent / 'lewm-lab'
    return sibling if sibling.is_dir() else REPO_ROOT


def _sync_lab(lab_dir: Path, run_dir: Path, run_id: str, push: bool) -> None:
    if (
        lab_dir.resolve() == REPO_ROOT.resolve()
        or not (lab_dir / '.git').exists()
    ):
        return
    rel = str(run_dir.relative_to(lab_dir))
    rc, _ = _git(['add', rel], lab_dir)
    if rc != 0:
        print(
            f'[run.py] warning: git add failed in {lab_dir}', file=sys.stderr
        )
        return
    rc, _ = _git(['commit', '-m', f'run: {run_id}'], lab_dir)
    if rc != 0:
        return
    if push:
        rc, _ = _git(['push'], lab_dir)
        if rc != 0:
            print(
                f'[run.py] warning: git push failed in {lab_dir}',
                file=sys.stderr,
            )


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        prog='scripts/research/run.py',
        description='Run a training, evaluation, or analysis command and record a run manifest.',
    )
    parser.add_argument('tag', help='Short run tag (e.g. tworoom_lewm_s0)')
    parser.add_argument(
        '--lab-dir',
        default=None,
        help='Path to lab directory (default: $LEWM_LAB_DIR or ../lewm-lab)',
    )
    parser.add_argument(
        '--no-push',
        action='store_true',
        help='Skip best-effort git push in lab repo',
    )
    parser.add_argument(
        '--no-sync',
        action='store_true',
        help='Skip git commit/push in lab repo',
    )
    if '--' not in argv:
        parser.error(
            'Pass the command to execute after "--", e.g.: run.py tag -- python ...'
        )
    split_at = argv.index('--')
    args = parser.parse_args(argv[:split_at])
    cmd = argv[split_at + 1 :]
    if not cmd:
        parser.error('Command after "--" cannot be empty.')
    return args, cmd


def main(argv: list[str] | None = None) -> int:
    args, cmd = parse_args(sys.argv[1:] if argv is None else argv)
    lab_dir = _resolve_lab_dir(args.lab_dir)
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d_%H%M%S')
    user = getpass.getuser()
    run_id = f'{stamp}_{user}_{args.tag}'
    run_dir = lab_dir / 'runs' / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    state, patch = _repo_state(REPO_ROOT)
    if patch:
        (run_dir / 'dirty.patch').write_text(patch + '\n')

    manifest = {
        'run_id': run_id,
        'tag': args.tag,
        'user': user,
        'host': socket.gethostname(),
        'command': cmd,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'started_utc': datetime.now(timezone.utc).isoformat(),
        **state,
    }
    manifest_path = run_dir / 'run_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    env = os.environ.copy()
    env['RUN_ID'] = run_id
    env['RUN_DIR'] = str(run_dir)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
    elapsed = time.perf_counter() - t0

    manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
    manifest['duration_sec'] = round(elapsed, 3)
    manifest['returncode'] = int(proc.returncode)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    if not args.no_sync:
        _sync_lab(lab_dir, run_dir, run_id, push=not args.no_push)
    return int(proc.returncode)


if __name__ == '__main__':
    raise SystemExit(main())
