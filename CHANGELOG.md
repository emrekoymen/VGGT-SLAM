# Changelog

## [Unreleased] – Milestone 0 Instrumentation
- Added optional drift diagnostics (singular values and projective row norms) to `GraphMap.write_poses_to_file` for downstream analysis.
- Captured pre/post optimization errors and per-factor residuals in `PoseGraph.optimize`, exposing a structured summary for evaluation tooling.
- Introduced `--log_metrics` CLI flag and `run_pipeline` helper in `main.py` to make pose logging reusable by automation scripts.
- Added `scripts/run_baseline_eval.py` to replay datasets in SL(4) and Sim(3) modes, store runtime summaries, and plot accumulated drift metrics under `assets/diagnostics/`.
- Added configurable SL(4) noise shaping (`make_sl4_noise`) with projective-focused penalties, projective regularizer factors, soft Sim(3) rails, and marginal covariance logging for tracking poorly constrained modes.
- Exposed new CLI controls (`--sl4_projective_scale`, `--projective_reg_weight`, `--sl4_soft_rails`, etc.) and plumbed them through the solver for experimentation during Milestone 1.
- Upgraded projective RANSAC with confidence-weighted sampling, weighted DLT refinement, degeneracy checks, and per-edge diagnostics (inlier ratio, RMS error, quality metrics) to stabilise SL(4) homography estimation.
- Added automatic fallbacks to Sim(3) when projective shear/projective terms exceed thresholds and surfaced evaluation metadata through `solver.edge_stats` and pipeline summaries.
- Submaps now record raw/processed intrinsics statistics; solver exports per-edge and per-submap diagnostics plus review flags for drift triage.
- Added calibration override (`--fix_intrinsics`), exponential moving average smoothing (`--intrinsics_alpha`), and a shared-intrinsics adjustment pass to enforce cross-submap consistency.
