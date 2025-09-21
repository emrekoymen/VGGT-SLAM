# Fixed Intrinsics Calibration Schema

The `--fix_intrinsics` flag expects a JSON file describing the camera calibration that
should replace VGGT’s predicted intrinsics before unprojection.

```json
{
  "fx": 1240.0,
  "fy": 1238.5,
  "cx": 960.0,
  "cy": 540.0
}
```

Field descriptions:

- **fx**, **fy** – focal length in pixels along the x and y axes.
- **cx**, **cy** – principal point in pixels.

All values are interpreted in the same pixel coordinates as the input images. No other
keys are required; additional keys are ignored. The loader validates that every key is
present and numeric before building the 3×3 calibration matrix:

```
[[fx, 0,  cx],
 [0,  fy, cy],
 [0,  0,  1 ]]
```

Store the JSON alongside a dataset and pass it to the pipeline:

```bash
python main.py --image_folder office_loop \
  --fix_intrinsics docs/examples/office_calib.json \
  --intrinsics_alpha 0.1 --shared_intrinsics
```

When the path is supplied, every submap is initialised with the calibrated matrix and the
intrinsics EMA is disabled automatically.
