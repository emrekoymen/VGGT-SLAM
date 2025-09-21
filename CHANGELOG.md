# Changelog

## [Unreleased] – SL(4) Drift Stabilisation

### Milestone 0 – Baseline Instrumentation
- `GraphMap.write_poses_to_file` now logs per-frame SL(4) diagnostics (singular values, projective norms) enabling drift tracking across revisions.
- `PoseGraph.optimize` surfaces initial/final LM error, runtime, per-factor residual snapshots, and marginal variances to highlight weakly constrained modes.
- `run_pipeline` helper and `--log_metrics` flag make pose/intrinsics logging reusable for scripts.
- Introduced `scripts/run_baseline_eval.py` to replay `office_loop` and custom datasets in SL(4)/Sim(3), plot accumulated drift, and persist regression summaries.

### Milestone 1 – SL(4) Regularisation
- Added `SL4NoiseConfig`/`make_sl4_noise` to emphasise projective components and centralise noise tuning.
- Implemented `ProjectiveRegularizerFactor` and optional Sim(3) “soft rails” (`--sl4_soft_rails`) to damp perspective drift while retaining SL(4) expressiveness.
- `PoseGraph` now attaches regularisers on node creation, pairs between-factors with Sim(3) projections, and records marginal diagnostics.
- CLI exposes `--projective_reg_weight`, `--sl4_projective_scale`, and soft-rail sigmas; documentation in `docs/sl4_regularization.md` covers recommended tuning.

### Milestone 2 – Robust Homography Estimation
- Replaced the projective RANSAC pipeline with confidence-weighted sampling, degeneracy checks (planarity, parallax), weighted DLT, and nonlinear refinement.
- Added quality metrics (condition number, projective row norms) and structured `HomographyEstimationResult` with fallbacks to Sim(3) plus review flags.
- Solver records per-edge diagnostics (`inlier_ratio`, `rms_error`, fallback reason) and logs them through `edge_stats`.

### Milestone 3 – Intrinsics Consistency
- Submaps capture raw vs. processed intrinsics, compute fx/fy/cx/cy statistics, and store review flags for regression triage.
- Solver supports fixed calibration (`--fix_intrinsics` with schema in `docs/calibration_schema.md`), EMA smoothing (`--intrinsics_alpha`), and shared post-optimization adjustments (`--shared_intrinsics`).
- Pipeline summaries now include `intrinsics_mode`, per-submap reports, and adjustment counts for auditing.

### Milestone 4 – Regression & Rollout
- `scripts/run_baseline_eval.py` sweeps named configs (`sl4_raw`, `sl4_ema`, `sl4_shared`, `sl4_fixed`, `sim3`), validates calibration paths, and emits JSON/CSV/Markdown summaries with drift metrics and loop statistics.
- Added rollout documentation: stabiliser tuning (`docs/sl4_regularization.md`), calibration schema (`docs/calibration_schema.md`), regression/testing guide (`docs/testing_rollout.md`), and release checklist (`docs/release_checklist.md`).
- README highlights new stabilisation flags and directs users to the testing guide for end-to-end comparisons.
