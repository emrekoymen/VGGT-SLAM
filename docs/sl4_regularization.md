# SL(4) Regularization and Soft Rails

Milestone 1 introduced tunable SL(4) stabilisation layers that can be combined to match a
scene’s conditioning:

## Noise shaping (`make_sl4_noise`)

`--sl4_noise_sigma` sets the base standard deviation for all 15 tangent directions. The
projective components (indices 12–14 by default) are divided by
`--sl4_projective_scale`, allowing you to tighten the unobservable modes without
inflating the SE(3) subspace.

## Projective regulariser factor

Setting `--projective_reg_weight > 0` adds a custom factor that penalises deviations of
the homography’s projective row from `[0, 0, 0, 1]`. This drives the solver back toward
Sim(3) when data does not strongly constrain the perspective terms. Increase the weight
for planar scenes; lower it for sequences that genuinely require projective behaviour.

## Sim(3) soft rails

`--sl4_soft_rails` pairs every SL(4) between-factor with a Sim(3) projection produced by
`project_sl4_to_sim3`. The additional factor reuses `--sl4_soft_rail_sigma` for the SE(3)
components and `--sl4_soft_rail_projective_sigma` for the projective entries. Soft rails
provide numerical damping during early iterations while still allowing SL(4) freedom once
other constraints tighten.

## Recommended Tuning Workflow

1. Start with the default SL(4) settings and record metrics with
   `scripts/run_baseline_eval.py`.
2. Increase `--projective_reg_weight` (e.g. 2.0 → 5.0) if drift remains despite sufficient
   coverage.
3. Enable `--sl4_soft_rails` when the graph is poorly seeded or when loop closures are
   sparse.
4. Combine soft rails with `--intrinsics_alpha` smoothing for indoor handheld footage to
   eliminate scale breathing between submaps.

See `CHANGELOG.md` for an overview of the implementation and refer to
`scripts/run_baseline_eval.py --help` for regression recipes.
