# Real-Only Classifier Baseline

Date: 2026-12-29
Model: ResNet-18 trained from scratch
Optimizer: AdamW
Learning rate: 0.001
Maximum epochs: 30
Early stopping patience: 8
Selection metric: Validation macro-F1
Seeds: 0, 1, 2

## Individual runs

| Training set | Seed | Best epoch | Best validation macro-F1 |
|---|---:|---:|---:|
| train20 | 0 | 30 | 0.4817 |
| train20 | 1 | 30 | 0.4572 |
| train20 | 2 | 2 | 0.1943 |
| train100 | 0 | 9 | 0.6214 |
| train100 | 1 | 10 | 0.6084 |
| train100 | 2 | 16 | 0.6143 |

## Aggregate results

| Training set | Mean validation macro-F1 | Population std |
|---|---:|---:|
| train20 | 0.3778 | 0.1594 |
| train100 | 0.6147 | 0.0065 |

## Observations

- The train100 baseline is substantially stronger and more stable across seeds.
- The train20 results show high variability across seeds.
- train20 seed 2 peaked at epoch 2 and early-stopped after 10 epochs.
- All three train20 runs reached approximately 99–100% training accuracy, while validation performance varied considerably.
- These results motivate investigating synthetic data augmentation under limited real-data conditions.

## Evaluation protocol

These are validation results used for model selection and baseline analysis.
The test set remains untouched and reserved for the final evaluation.
