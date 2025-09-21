# Testing the SL(4) Stabilisation Rollout

This guide shows how to benchmark the upgraded pipeline against the previous baseline
using the regression harness introduced in Milestone 4.

## 1. Prepare datasets

- Unzip the bundled `office_loop.zip` into `assets/office_loop/`.
- Optionally supply an external dataset via `--extra-dataset` (must contain RGB frames).

## 2. Capture a legacy baseline (pre-upgrade)

Checkout the commit you want to compare against and run:

```bash
python scripts/run_baseline_eval.py \
  --office-loop assets/office_loop \
  --output-root assets/diagnostics/baseline_legacy
```

This produces JSON, CSV, and PNG diagnostics for SL(4) and Sim(3) with the legacy
behaviour.

## 3. Run the upgraded regressions

Return to the current branch and execute:

```bash
python scripts/run_baseline_eval.py \
  --office-loop assets/office_loop \
  --output-root assets/diagnostics/baseline_modern \
  --intrinsics-alpha 0.1 \
  --shared-threshold 5e-4 \
  --calibration-json path/to/calib.json
```

The script now evaluates the following configurations by default:

- `sl4_raw`: vanilla SL(4) with instrumentation.
- `sl4_ema`: SL(4) with intrinsics smoothing (uses `--intrinsics-alpha`).
- `sl4_shared`: smoothing + shared intrinsics adjustment.
- `sl4_fixed`: fixed intrinsics when `--calibration-json` is provided.
- `sim3`: Sim(3) guard rail for comparison.

Results are summarised in:

- `baseline_eval_summary.json` – full metadata for programmatic analysis.
- `baseline_eval_summary.csv` – spreadsheet-friendly view.
- `baseline_eval_summary.md` – Markdown table for reports.

Each run directory also contains per-configuration `summary.json`, drift plots, and pose
logs.

## 4. Compare outcomes

Use `diff`/`meld` or a spreadsheet to compare the new `baseline_eval_summary.csv` with the
legacy version. Focus on:

- `scale_drift`, `shear_drift`, `projective_bias` columns.
- Loop closure success (`loop_closures`, `loop_success`).
- Intrinsics mode/adjustment counts to ensure the selected strategy engaged.

## 5. Spot-check submaps

For outlier runs, inspect the per-run `summary.json` and the recorded
`intrinsics_report` entry. If a submap lists review flags
(e.g. `shared_intrinsics_adjustment`), re-run the pipeline with
`--vis_map` to visualise the behaviour.

Following this checklist before shipping ensures the upgraded SL(4) regularisation and
intrinsics smoothing provide measurable improvement over the legacy pipeline.
