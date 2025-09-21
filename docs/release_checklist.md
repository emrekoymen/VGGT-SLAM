# Release Checklist

Before cutting a release with the SL(4) stabilisation upgrades, complete the following:

1. **Unit & numerical tests**
   - Verify the SL(4) projective regulariser and soft-rail factors compile by running
     `python -m compileall vggt_slam/factors.py vggt_slam/graph.py`.
   - Execute any local regression tests covering `ransac_projective` weighting and
     intrinsics smoothing logic.

2. **Regression sweep**
   - Run `scripts/run_baseline_eval.py` on `assets/office_loop` and at least one external
     dataset with the default configuration set. Confirm `baseline_eval_summary.csv`
     shows improved drift metrics versus the legacy baseline.

3. **Sim(3) sanity check**
   - Re-run the evaluation with `--configs sim3` to ensure the fallback mode still
     behaves as expected.

4. **Intrinsics audit**
   - Inspect `intrinsics_report` in the generated summaries; large standard deviations or
     frequent `shared_intrinsics_adjustment` flags should trigger a manual review.

5. **Documentation**
   - Update `README.md` if installation or flag defaults changed.
   - Ensure calibration JSONs referenced in documentation are stored under `docs/`.

Completing this checklist guarantees the published binary includes both the
instrumentation and the regression artefacts required to validate the rollout.
