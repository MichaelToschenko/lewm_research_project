# Latent World Model Diagnostic Benchmark (Two-Room)

A clean, reproducible diagnostic benchmark built on [`stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel) that decomposes planning failures of latent world models into three orthogonal components: **Model** (dynamics), **Cost** (latent objective), and **Search** (planner).

Every model is evaluated across all **8 configurations** of the $2^3$ factorial cube (`Model x Cost x Search`) across **8 training seeds (`0..7`)** and **4 horizon offsets** ($k \in \{25, 50, 100, 200\}$, 250 test starts x 4 offsets = 1,000 tasks, planning budget $2k$ steps).

For details on the base model and add-ons (`Fast-LeWM`, `Value-Guided JEPA`, `PGD`, `LeWAM`, `H-JEPA`, `PLDM`), see [`docs/models.md`](docs/models.md).

---

## Current Results on Two-Room (8 Seeds)

Success rate (%, mean across seeds `0..7` +/- 95% Student CI). Rows 4 and 8 use the simulator and exact shortest-path step cost, so they are model-free and evaluated once.

### Base LeWM (CEM, 8 Seeds)

| Row | Model | Cost | Search | Oracle Replaced | k=25 | k=50 | k=100 | k=200 |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | LeWM | Latent L2 | CEM | None (base LeWM) | 94.3 +/- 1.6 | 58.0 +/- 6.6 | 29.2 +/- 3.3 | 6.2 +/- 1.1 |
| 2 | Simulator | Latent L2 | CEM | Model | 94.7 +/- 1.4 | 57.4 +/- 7.4 | 30.0 +/- 2.7 | 7.7 +/- 1.5 |
| 3 | LeWM | Exact steps | CEM | Cost | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 99.9 +/- 0.2 | 100.0 +/- 0.1 |
| 4 | Simulator | Exact steps | CEM | Model + Cost | 100.0 | 100.0 | 100.0 | 100.0 |
| 5 | LeWM | Latent L2 | Enumeration | Search | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 80.9 +/- 8.3 | 28.6 +/- 7.2 |
| 6 | Simulator | Latent L2 | Enumeration | Model + Search | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 92.8 +/- 5.3 | 48.2 +/- 9.2 |
| 7 | LeWM | Exact steps | Enumeration | Cost + Search | 99.0 +/- 0.7 | 97.3 +/- 1.5 | 91.5 +/- 7.1 | 70.4 +/- 13.1 |
| 8 | Simulator | Exact steps | Enumeration | All (oracle) | 100.0 | 100.0 | 100.0 | 100.0 |

### Base LeWM + PGD (1st-Order Search, 8 Seeds)

| Row | Model | Cost | Search | Oracle Replaced | k=25 | k=50 | k=100 | k=200 |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | LeWM | Latent L2 | PGD | None (LeWM + PGD) | 99.5 +/- 0.3 | 88.2 +/- 4.9 | 56.8 +/- 4.8 | 23.0 +/- 4.2 |
| 2 | Simulator | Latent L2 | PGD | Model | 99.6 +/- 0.5 | 87.4 +/- 4.8 | 65.3 +/- 5.6 | 34.8 +/- 5.8 |
| 3 | LeWM | Exact steps | PGD | Cost | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 99.7 +/- 0.4 | 99.0 +/- 1.1 |
| 4 | Simulator | Exact steps | PGD | Model + Cost | 100.0 | 100.0 | 100.0 | 100.0 |
| 5 | LeWM | Latent L2 | Enumeration | Search | 100.0 +/- 0.0 | 100.0 +/- 0.0 | 80.8 +/- 8.4 | 28.7 +/- 7.2 |
| 6 | Simulator | Latent L2 | Enumeration | Model + Search | 100.0 +/- 0.0 | 100.0 +/- 0.1 | 92.9 +/- 5.1 | 48.4 +/- 9.5 |
| 7 | LeWM | Exact steps | Enumeration | Cost + Search | 98.8 +/- 0.8 | 97.4 +/- 1.5 | 91.6 +/- 6.9 | 70.6 +/- 13.0 |
| 8 | Simulator | Exact steps | Enumeration | All (oracle) | 100.0 | 100.0 | 100.0 | 100.0 |

**Key findings:**
- **Short and medium horizons ($k = 25, 50$):** Under CEM, dynamics error is negligible (`r2 approx r1`) and fixing either Cost (`r3`) or Search (`r5`) alone reaches `100.0%`. Upgrading search to PGD lifts `r1` from `94.3%` to `99.5%` at $k = 25$ and from `58.0%` to `88.2%` at $k = 50$ on frozen Base LeWM weights.
- **Long horizons ($k = 100, 200$):** Latent L2 cost remains the dominant bottleneck. Under CEM at $k = 200$, replacing only Cost (`r3`) jumps from `6.2%` to `100.0%`, while exhaustive search over latent L2 (`r5`) reaches only `28.6%` (`48.2%` even with the exact simulator in `r6`).
- **First-order PGD improves latent-cost planning and exposes dynamics error:** At $k = 200$, PGD raises `r1` from `6.2%` to `23.0%` and `r2` from `7.7%` to `34.8%` (`r2 - r1 = +11.8 pp` vs `+1.5 pp` under CEM), while exact-cost planning (`r3 = 99.0%`) still leaves a `76.0 pp` cost gap relative to `r1`.
- **Model exploitation increases with search strength:** With exact step cost on frozen LeWM dynamics at $k = 200$, success drops mildly from CEM (`r3 = 100.0%`) to PGD (`r3 = 99.0%`) and sharply under exhaustive $17^5$ search (`r7 = 70.4%` / `70.6%`), showing that stronger search exploits OOD pockets in learned latent dynamics.

---

## Installation

```bash
uv venv --python=3.11 && source .venv/bin/activate
uv sync --extra all --group dev
```

Datasets and checkpoints default to `$STABLEWM_HOME` (`~/.stable_worldmodel/`). Set `LOCAL_DATASET_DIR` to load the Two-Room HDF5 dataset (`tworoom_final_s2p5.h5`) from a custom directory.

---

## Unified Run Command

All training, evaluation, and aggregation runs use one unified CLI wrapper:

```bash
python scripts/research/run.py <tag> -- <command...>
```

It records `run_manifest.json` (git SHA, branch, dirty flag, untracked files, command, runtime, exit code) and `dirty.patch` (if uncommitted edits exist) into `<lab_dir>/runs/<run_id>/` (defaults to `$LEWM_LAB_DIR`, `../lewm-lab`, or `./runs`).

### Examples

**1. Train one seed of Base LeWM on Two-Room:**
```bash
python scripts/research/run.py tworoom_lewm_s0 -- \
  python scripts/train/lewm.py --config-name tworoom_lewm seed=0
```

**2. Train one seed of Fast-LeWM on Two-Room:**
```bash
python scripts/research/run.py tworoom_fast_lewm_s0 -- \
  python scripts/train/fast_lewm.py --config-name tworoom_fast_lewm seed=0
```

**3. Evaluate a row (`1..8`) on the frozen 1,000-task Two-Room benchmark (`--search {cem,pgd}`):**
```bash
python scripts/research/run.py tworoom_eval_s0_r1 -- \
  python scripts/research/tworoom/eval.py \
    --row 1 \
    --search {cem,pgd} \
    --ckpt checkpoints/lewm_tworoom_s0/weights_epoch_10.pt \
    --tasks benchmark/tworoom/tasks/tasks.parquet \
    --out-dir outputs/s0
```

**4. Aggregate per-seed results into the 8-row table and conditional-effect summary:**
```bash
python scripts/research/run.py tworoom_analyze -- \
  python scripts/research/tworoom/analyze.py \
    --roots outputs/s0 outputs/s1 outputs/s2 outputs/s3 outputs/s4 outputs/s5 outputs/s6 outputs/s7 \
    --out-dir outputs/summary
```

---

## Repository Layout

- `stable_worldmodel/envs/two_room/collision.py` - exact swept collision physics for `TwoRoomEnv`.
- `stable_worldmodel/wm/fast_lewm/` - Fast-LeWM parallel action-prefix multi-horizon world model and KV-cached $17^5$ tree evaluator.
- `scripts/train/lewm.py`, `scripts/train/config/tworoom_lewm.yaml` - Base LeWM training with episode-level splits and optional `trackio` logging.
- `scripts/train/fast_lewm.py`, `scripts/train/config/{tworoom,pusht}_fast_lewm.yaml` - Fast-LeWM training with strict episode-level splits and offline CSV/TrackIO logging.
- `scripts/research/run.py` - unified CLI wrapper for reproducible runs and manifest logging.
- `scripts/research/tworoom/geometry.py` - Two-Room free-space projection, swept simulator rollout, and exact $D_\infty / S$ shortest-path distance.
- `scripts/research/tworoom/oracles.py` - GPU frame renderer (including STE), action scaler, differentiable wall pushout, soft-kNN cost, 2 px bilinear grid lookup, HDF5 frame reader, and 2 px lattice 1-NN position reader.
- `scripts/research/tworoom/eval.py` - 8-row (`Model x Cost x Search`) evaluator supporting CEM and PGD with 100% trajectory logging.
- `scripts/research/tworoom/analyze.py` - 8-seed table, 95% Student CI, and conditional-effect summary.
- `benchmark/tworoom/` - frozen episode splits (`splits/`) and 1,000-task benchmark list (`tasks/`).
- `docs/models.md` - base model and add-ons reference.
- `tests/research/test_tworoom_benchmark.py` - unit tests for swept collisions, geodesic distance, PGD oracles and logging, table/CI aggregation, and the unified runner.

---

## Running Tests

```bash
pytest tests/research/test_tworoom_benchmark.py tests/wm/test_fast_lewm.py tests/planning/test_evaluator.py tests/planning/solver/test_continuous.py
```

---

## Upstream Base

Built on [`galilai-group/stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel) (kept untouched on branch `main`).
