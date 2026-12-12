# ANC1_Slim training code

Training code of ANC1_Slim (YOLO-RK3588 in the report) whose recipes
a run config cannot describe: two phases, and pretraining on Colab.
The model itself is `ai/models/anc1_slim_scratch/`.

## Lines

| Folder | Line | Recipe |
|---|---|---|
| `scratch/` | From random weights, local GPU | Phase 1: `ppe_6class`, 768, mosaic, 185 epochs, AdamW lr0 0.001. Phase 2: `ppe_6class_4x3`, 576x768 `rect=True`, 20 epochs, AdamW lr0 5e-5 |
| `colab/` | COCO2017 pretraining, Colab Pro | Stage 1: COCO2017, 640, 300 epochs, SGD lr0 0.01. Stage 2: phase 2a on `ppe_6class` at 768, then phase 2b on `ppe_6class_4x3` at 576x768, 3 seeds |

## Files

| File | Role |
|---|---|
| `scratch/train_phase1.py` | Phase 1 of one seed, checks the architecture and the optimizer at the start |
| `scratch/train_phase2.py` | Phase 2 of one seed from its phase 1 `best.pt`, checks the weight transfer and the 576x768 batches |
| `colab/colab_utils.py` | Drive sync and restore, checkpoint state, checks, manifests, figures, COCO and 576x768 evaluation |
| `colab/train_stage1_coco.py` | Stage 1, resumable every epoch |
| `colab/train_stage2_ppe.py` | Stage 2, phases 2a and 2b per seed, winner picked on `valid` only |
| `colab/ANC1_Slim_Colab_Pro_Standard_YOLO.ipynb` | Colab notebook that unzips the code and runs the stages: the copy that ran (see Provenance), outputs removed |
| `colab/pack_ppe_for_drive.sh` | Builds `upload_to_drive/` (code zip, notebook, dataset tars, `SHA256SUMS.txt`) |
| `colab/yamls/` | 80-class and 6-class yaml; the 6-class one is byte-identical to `ai/models/anc1_slim_scratch/anc1_slim_scratch.yaml` |

## Run

Scratch, from the ai repo root, one seed:

```bash
../.venv/bin/python -m ai.research.anc1_slim.scratch.train_phase1 --seed 0
../.venv/bin/python -m ai.research.anc1_slim.scratch.train_phase2 --seed 0
```

Runs are written to `scratch/runs/ANC1_Slim_768_p{1,2}_s<seed>/`
(gitignored). The imported runs are
`experiments/runs/ppe_6class_4x3_anc1_slim_scratch_205ep_s<seed>/`.

Colab: run `colab/pack_ppe_for_drive.sh`, upload `upload_to_drive/`
to `MyDrive/rk3588_anc1_coco300/uploads/`, then run the notebook
cells in order. A disconnected session resumes from Drive when the
cells are run again.

## Provenance

The code here is the code that ran, plus the lint fixes and path
changes listed below. Each `.py` file, and each notebook code cell
(against the notebook that ran, see below), was compared with its original as an AST (docstrings, annotations and
`strict=False` ignored); the only differences are these:

| Change | Where |
|---|---|
| One import per line, imports sorted, unused imports removed (`json`, `torch`) | All files |
| Long lines wrapped, same strings | All files |
| `assert a and b` split into two asserts with the same message | `train_phase1.py`, `train_phase2.py`, `colab_utils.py`, `train_stage2_ppe.py`, notebook cell 11 |
| `zip(..., strict=False)`, `Path.replace` for `os.replace`, `contextlib.suppress` for `try/except/pass`, `dt.UTC` for `dt.timezone.utc` (Python 3.11 or later) | `colab_utils.py`, `train_stage2_ppe.py` |
| `should_restore` built as one `or` of the four original conditions | `colab_utils.restore_run_from_drive` |
| Dict check moved after the `try` (it cannot raise) | `colab_utils._try_load_ckpt` |
| `.items()` loop in place of `cols[k]` | `colab_utils._load_results_csv` |
| `lines.extend(...)` in place of an `append` loop | `train_stage2_ppe._aggregate_3seed_valid` |
| `import ultralytics` moved to the top of cell 7; unused `import os` removed from cells 3, 5 and 7 | notebook |
| Paths from `ai.paths`, yaml from `ai/models/anc1_slim_scratch/` | `scratch/` |
| Paths fixed for this folder, `eval_colab_rknn_local.py` no longer packed (local RKNN export belongs to the standard pipeline) | `pack_ppe_for_drive.sh` (not AST-compared, shell) |

`noqa` kept or added:

- `PLR0912, PLR0915`: four long functions keep the structure that ran
  (`plot_paper_training_curves`, `eval_ppe_rect_576x768`, stage 1
  `main`, `run_phase_2b`).
- `BLE001`: `_try_load_ckpt` catches any error of a torn checkpoint.
- `E402`: `from colab_utils import` after the `sys.path` insert (from
  the originals); `import ultralytics` after `pip install` in cell 5.
- `F811`: `import sys` repeated in cell 17, so the cell runs on its own
  after a reconnect.

### Notebook

The notebook here is the one that ran on Colab, downloaded from
`MyDrive/rk3588_anc1_coco300/uploads/` on 2026-12-12 (sha256
`36d39bdab103ff0b1a1de0239ad147a9446ae68fa8bf7d24ce5e55a6de17376e`,
with outputs). It was edited on Colab after packing; three code cells
differ from the packed notebook (`5cd572ee...`, table below):

| Cell | Edit made on Colab |
|---|---|
| 3 | Unmount, then `drive.mount(..., force_remount=True)` |
| 5 | `run_with_drive_log` writes the log on local disk and copies it over the Drive log every 60 s, so the Drive log holds only the last session |
| 13 | Writes `.COMPLETE` for a stage 2 run whose `results.csv` has all epochs but no flag (session cut before the flag) |

Outputs and per-cell Colab metadata (user id, timings) are removed;
the notebook metadata keeps the GPU type (L4, high memory). The cell
outputs are kept on disk with the runs, in `logs/notebook_outputs.txt`.

### Originals

| Original (meta repo `tmp/01_research/`) | sha256 |
|---|---|
| `2026-12-06_anc1-slim-4x3/train_phase1.py` | `b66be8f2aff8f4358954b304a7a4cd97d3613fa742176708bf06f5bb5e780b10` |
| `2026-12-06_anc1-slim-4x3/train_phase2.py` | `bab1489321bce51dfb710db8c0df027330bed694a4e2ff1f62d5b80346fd2e70` |
| `2026-12-09_anc1-slim-coco-colab/colab_utils.py` | `102cc053998cd9bfceaed1a202f995f1e4a19f04a488ed75380ad6887238d461` |
| `2026-12-09_anc1-slim-coco-colab/train_stage1_coco.py` | `96e44cf5f2799815219dcbc8d93d29f7254444f7eedb4bd6a2b3b62d9bec04af` |
| `2026-12-09_anc1-slim-coco-colab/train_stage2_ppe.py` | `9c8cfd62d1699147f8d47c1da0ddaace29d25ae94657daba74567e13b7a0bc5f` |
| `2026-12-09_anc1-slim-coco-colab/ANC1_Slim_Colab_Pro_Standard_YOLO.ipynb` | `5cd572ee9ecdf86d0862b4031431ef2d264e189139aba568f75f7f52b9de46f7` |
| `2026-12-09_anc1-slim-coco-colab/pack_ppe_for_drive.sh` | `561ca01932083e68021fcdf320290be391b136c5e91455889b02d66136881215` |
| `colab_code.zip` sent to Colab (holds the three Colab `.py` files above byte for byte) | `1277895129756a1214db147bf7a0c895aedcb671e8c59391f3150401e2c64760` |

The six scratch runs (p1 and p2, seeds 0 to 2) have `args.yaml`
values equal to the recipe of `scratch/`.
