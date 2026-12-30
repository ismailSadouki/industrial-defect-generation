# Day 2 — Generative Models Progress

Date: 2026-12-30

## 1. Model training

| Model | Dataset size | Status |
|---|---:|---|
| CVAE | 20 | Completed — 200 epochs |
| CVAE | 100 | Completed — 200 epochs |
| DDPM | 20 | Training process finished; checkpoints available |
| DDPM | 100 | Training launched; still running at last inspection |

CVAE final validation losses:
- Size 20: 2406.51
- Size 100: 1605.50

DDPM size 100, last observed at epoch 65:
- Training loss: 0.02600
- Validation loss: 0.03269
- Best validation loss: 0.03108

Best and last checkpoints exist for all four model configurations.
The DDPM size 100 job was intentionally left running.

## 2. Sample generation

Generation outputs and metadata exist for:
- CVAE, size 20 and 100
- DDPM, size 20 and 100

Smoke generation: 8 images per class.
Full generation: 200 images per class (1,200 images per configuration).

Metadata records model, training size, checkpoint, seed, image shape,
value range, class mapping, and configuration hash.

## 3. Classifier baselines

Six-class ResNet-18 classifier results are recorded in
`classification_summary.csv`.

Best test macro-F1 by training condition:
- Real data, size 100: 0.5845
- CVAE augmentation, size 100: 0.5838
- DDPM augmentation, size 100: 0.5655
- Oversampling, size 100: 0.5952

At size 20, augmentation and oversampling improve over the real-only
baseline. Oversampling performs best among the reported conditions.

## 4. Generative evaluation

KID and coverage results are recorded in
`evaluation/results/generative_metrics.json`.

| Generator | KID | Macro coverage |
|---|---:|---:|
| CVAE 20 | 1.8049 | 0.2083 |
| DDPM 20 | 40.4130 | 0.0000 |
| CVAE 100 | 1.4351 | 0.2737 |
| DDPM 100 | 2.5054 | 0.1064 |

These are ResNet-18 feature-space evaluation metrics, not direct
human assessments of image quality.

## 5. Memorization

Memorization evaluation is recorded in
`evaluation/results/memorization_metrics.json`.
No exact duplicates were detected among the evaluated generated images.

## 6. Remaining shared-task items

- Cross-review and PR merge: not confirmed.
- Test suite: not rerun, as agreed.
- DDPM size 100: still running at last inspection.
- GAN: postponed until DDPM training is complete and stable.
- Day 2 tag: pending.
