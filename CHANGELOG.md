# Changelog

## [Unreleased] – Milestone 0 Instrumentation
- Added optional drift diagnostics (singular values and projective row norms) to `GraphMap.write_poses_to_file` for downstream analysis.
- Captured pre/post optimization errors and per-factor residuals in `PoseGraph.optimize`, exposing a structured summary for evaluation tooling.
- Introduced `--log_metrics` CLI flag and `run_pipeline` helper in `main.py` to make pose logging reusable by automation scripts.
- Added `scripts/run_baseline_eval.py` to replay datasets in SL(4) and Sim(3) modes, store runtime summaries, and plot accumulated drift metrics under `assets/diagnostics/`.
