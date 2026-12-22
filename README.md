# Latent World Model Diagnostic Benchmark (Two-Room)

A clean, reproducible diagnostic benchmark built on [`stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel) that decomposes planning failures of latent world models into three orthogonal components: **Model** (dynamics), **Cost** (latent objective), and **Search** (planner).

Every model is evaluated across all **8 configurations** of the $2^3$ factorial cube (`Model x Cost x Search`) and attributed using exact 3-player **Shapley values** across **8 training seeds (`0..7`)** and **4 horizon offsets** ($k \in \{25, 50, 100, 200\}$, 250 test starts x 4 offsets = 1,000 tasks, planning budget $2k$ steps).

For details on the base model and planned add-ons (`VLWM`, `Value-Guided JEPA`, `GD / PGD`, `LeWAM`, `H-JEPA`, `PLDM`), see [`docs/models.md`](docs/models.md).

---

## Current Results: Base LeWM on Two-Room (8 Seeds)

Success rate (%, mean across seeds `0..7` +/- 95% Student CI). Rows 4 and 8 use the simulator and exact shortest-path step cost, so they are model-free and evaluated once.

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

### Shapley Decomposition of the Gap (`Row 8 - Row 1`, percentage points)

| Component | k=25 | k=50 | k=100 | k=200 |
| :--- | :---: | :---: | :---: | :---: |
| **Total gap (`r8 - r1`)** | **5.6 +/- 1.6** | **42.0 +/- 6.6** | **70.8 +/- 3.3** | **93.8 +/- 1.1** |
| **Cost** | 2.6 +/- 0.7 | 20.7 +/- 3.5 | 39.4 +/- 2.6 | **70.8 +/- 3.1** |
| **Search** | 2.6 +/- 0.7 | 20.7 +/- 3.4 | 26.3 +/- 5.1 | 9.3 +/- 4.9 |
| **Model** | 0.4 +/- 0.3 | 0.7 +/- 0.8 | **5.1 +/- 3.1** | **13.6 +/- 5.0** |

**Key findings:**
- **Short and medium horizons ($k = 25, 50$):** Dynamics errors are negligible (`r2 approx r1`); fixing either Cost (`r3`) or Search (`r5`) alone reaches `100%`.
- **Long horizons ($k = 100, 200$):** Latent L2 cost is the dominant bottleneck (`70.8 pp` of the `93.8 pp` gap at $k=200$). Replacing only Cost with exact shortest-path steps while keeping LeWM and CEM (`r3`) achieves `100.0%`.
- **Model exploitation under strong search:** Exhaustive $17^5$ search with exact step cost (`r7`) drops LeWM from `100.0%` (`r3`) down to `70.4%` at $k=200$, showing that stronger search exploits OOD pockets in learned latent dynamics.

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

**2. Evaluate a row (`1..8`) on the frozen 1,000-task Two-Room benchmark:**
```bash
python scripts/research/run.py tworoom_eval_s0_r1 -- \
  python scripts/research/tworoom/eval.py \
    --row 1 \
    --ckpt checkpoints/lewm_tworoom_s0/weights_epoch_10.pt \
    --tasks benchmark/tworoom/tasks/tasks.parquet \
    --out-dir outputs/s0
```

**3. Aggregate per-seed results into the 8-row table and Shapley summary:**
```bash
python scripts/research/run.py tworoom_analyze -- \
  python scripts/research/tworoom/analyze.py \
    --roots outputs/s0 outputs/s1 outputs/s2 outputs/s3 outputs/s4 outputs/s5 outputs/s6 outputs/s7 \
    --out-dir outputs/summary
```

---

## Repository Layout

- `stable_worldmodel/envs/two_room/collision.py` - exact swept collision physics for `TwoRoomEnv`.
- `scripts/train/lewm.py`, `scripts/train/config/tworoom_lewm.yaml` - Base LeWM training with episode-level splits and optional `trackio` logging.
- `scripts/research/run.py` - unified CLI wrapper for reproducible runs and manifest logging.
- `scripts/research/tworoom/geometry.py` - Two-Room free-space projection, swept simulator rollout, and exact $D_\infty / S$ shortest-path distance.
- `scripts/research/tworoom/oracles.py` - GPU frame renderer, action scaler, HDF5 frame reader, and 2 px lattice 1-NN position reader.
- `scripts/research/tworoom/eval.py` - 8-row (`Model x Cost x Search`) evaluator.
- `scripts/research/tworoom/analyze.py` - 8-seed table, 95% Student CI, and Shapley decomposition.
- `benchmark/tworoom/` - frozen episode splits (`splits/`) and 1,000-task benchmark list (`tasks/`).
- `docs/models.md` - base model and planned add-ons reference.
- `tests/research/test_tworoom_benchmark.py` - unit tests for swept collisions, geodesic distance, Shapley attribution, and the unified runner.

---

## Running Tests

```bash
pytest tests/research/test_tworoom_benchmark.py
```

---

## Upstream Base

Built on [`galilai-group/stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel) (kept untouched on branch `main`).
