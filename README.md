# Ocular Rigid Registration

A PyTorch pipeline for **subject-level cross-validation** and **rigid propagation of ocular MRI labels** across dynamic 3D frames.

The model estimates a six-degree-of-freedom transform for each eye:

- three rotations: `rx`, `ry`, `rz`;
- three translations: `tx`, `ty`, `tz`.

The predicted transform is applied to a reference segmentation with a spatial transformer. Because the output is constrained to a rigid transform, label geometry is preserved rather than independently re-segmented in every frame.

## Intended labels

The current implementation preserves the first four values in `Eye_mask.nii`:

| Value | Structure |
|---:|---|
| 1 | Right vitreous body central part |
| 2 | Left vitreous body central part |
| 3 | Right anterior chamber |
| 4 | Left anterior chamber |

The right eye uses labels `(1, 3)` and the left eye uses labels `(2, 4)`. Separate models are used because the eyes can move independently.

## Network

```text
reference 3D MRI + moving 3D MRI
                 │
          channel concatenation
                 │
        3D CNN feature encoder
                 │
       4 × 4 × 4 spatial features
                 │
         fully connected regressor
                 │
    rx, ry, rz, tx, ty, tz (6-DoF)
                 │
          spatial transformer
                 │
       rigidly propagated label mask
```

This is a **3D CNN-based rigid registration network**, not a voxel-wise U-Net segmentation network.

## Data layout

```text
data_root/
  subject_001/
    meandyn.nii.gz       # 3D reference image
    Eye_mask.nii.gz      # 3D reference labels
    rdynamic.nii.gz      # 4D dynamic MRI, e.g. 60 frames
  subject_002/
    ...
```

`.nii` files are also supported. Spatial dimensions of all three files must match.

> Do not upload patient MRI, identifiers, trained checkpoints, or derived subject-level results to a public repository unless they are explicitly approved for public release.

## Installation

### Editable installation

```bash
git clone <repository-url>
cd ocular-rigid-registration
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e .
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -e .
```

For CUDA, install the appropriate PyTorch build for your system before or after `pip install -e .`.

## Five-fold cross-validation and final training

PowerShell:

```powershell
ocular-rigid train-cv `
  --data-root "D:\path\to\ocular_dataset" `
  --output-dir "D:\path\to\results\eye_roi_1to4_cv" `
  --folds 5 `
  --epochs 30 `
  --final-epochs 30 `
  --samples-per-subject 40 `
  --validation-samples-per-subject 20 `
  --batch-size 2
```

Bash:

```bash
ocular-rigid train-cv \
  --data-root /path/to/ocular_dataset \
  --output-dir ./results/eye_roi_1to4_cv \
  --folds 5 \
  --epochs 30 \
  --final-epochs 30 \
  --samples-per-subject 40 \
  --validation-samples-per-subject 20 \
  --batch-size 2
```

All folds are split **by subject**, not by frame.

### Training outputs

```text
output_dir/
  config.json
  cross_validation_results.csv
  cross_validation_summary.json
  fold_1/
    right/best.pt
    left/best.pt
  ...
  final_models/
    right/best.pt
    left/best.pt
```

## Dynamic-frame inference

```powershell
ocular-rigid infer `
  --data-root "D:\path\to\ocular_dataset" `
  --model-dir "D:\path\to\results\eye_roi_1to4_cv\final_models"
```

Each subject receives:

```text
<subject>_eye_roi_1to4_60f_pred.nii.gz
<subject>_right_rigid_params.npy
<subject>_left_rigid_params.npy
```

The predicted NIfTI has shape `X × Y × Z × T` and values `0, 1, 2, 3, 4`.

## Optional real-frame Dice

Cross-validation in this repository uses known synthetic rigid transforms generated from each held-out subject's `meandyn.nii` and `Eye_mask.nii`. To calculate Dice on real dynamic frames, provide a manually labeled 4D mask such as:

```text
subject_001/rdynamic_mask.nii.gz
```

Then run:

```powershell
ocular-rigid infer `
  --data-root "D:\path\to\ocular_dataset" `
  --model-dir "D:\path\to\results\eye_roi_1to4_cv\final_models" `
  --ground-truth-name "rdynamic_mask"
```

This produces per-frame Dice CSV and summary JSON files.

## Current experimental result

An internal 11-subject, five-fold experiment produced the following **synthetic held-out-subject rigid-motion Dice**:

| Eye | Hard Dice, mean ± SD |
|---|---:|
| Right | 0.8170 ± 0.0185 |
| Left | 0.8046 ± 0.0255 |

These numbers must **not** be described as performance on manually labeled real dynamic frames. Real-frame evaluation remains necessary for a paper or clinical-performance claim.

## Methodological limitations

- Training motion is synthetically generated from the reference image.
- The method assumes the selected structures move rigidly.
- The current four labels are evaluated as right-eye and left-eye foreground groups during network training.
- Small structures may require per-label losses or higher-resolution crops.
- NIfTI orientation, affine consistency, and label definitions must be verified before training.
- Real dynamic contrast changes may differ from the intensity augmentation used here.

## Reproducibility

The validation dataset uses deterministic synthetic transforms. Training uses seeded subject splits and records each fold's subject IDs in the output directory.

Run the smoke tests with:

```bash
pip install pytest
pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
