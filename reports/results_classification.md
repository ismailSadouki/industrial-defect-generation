# Classification Experiment Results

## Experimental protocol

- Classifier: ResNet-18.
- Classes: six defect categories.
- Training subsets: 20 or 100 real images per class.
- Conditions: real, VAE augmentation, DDPM augmentation, and size-matched oversampling.
- Three random seeds per condition and training size.
- Primary metric: macro-F1.
- Results are reported as mean ± sample standard deviation across the three seeds.
- Test metrics are read from the existing evaluation results. No test evaluation or model training was performed by this script.

## Aggregate results

| Condition | Size | Val Macro-F1 | Test Macro-F1 | Val Balanced Acc. | Test Balanced Acc. | Val Accuracy | Test Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| real | 20 | 0.3778 ± 0.1594 | 0.3791 ± 0.1562 | 0.4334 ± 0.1105 | 0.4326 ± 0.1022 | 0.4359 ± 0.1873 | 0.4336 ± 0.1775 |
| real | 100 | 0.6147 ± 0.0065 | 0.5845 ± 0.0048 | 0.6322 ± 0.0033 | 0.6000 ± 0.0139 | 0.6773 ± 0.0151 | 0.6464 ± 0.0101 |
| vae | 20 | 0.4656 ± 0.0108 | 0.4540 ± 0.0174 | 0.4836 ± 0.0195 | 0.4663 ± 0.0148 | 0.5227 ± 0.0152 | 0.5143 ± 0.0136 |
| vae | 100 | 0.6039 ± 0.0111 | 0.5838 ± 0.0101 | 0.6317 ± 0.0105 | 0.6029 ± 0.0054 | 0.6540 ± 0.0073 | 0.6348 ± 0.0123 |
| ddpm | 20 | 0.4233 ± 0.0156 | 0.4177 ± 0.0216 | 0.4391 ± 0.0188 | 0.4305 ± 0.0134 | 0.4772 ± 0.0192 | 0.4658 ± 0.0154 |
| ddpm | 100 | 0.5944 ± 0.0075 | 0.5655 ± 0.0072 | 0.6231 ± 0.0098 | 0.5888 ± 0.0090 | 0.6505 ± 0.0074 | 0.6245 ± 0.0045 |
| oversample | 20 | 0.4835 ± 0.0047 | 0.4811 ± 0.0069 | 0.5145 ± 0.0142 | 0.5065 ± 0.0171 | 0.5503 ± 0.0119 | 0.5455 ± 0.0167 |
| oversample | 100 | 0.6258 ± 0.0119 | 0.5952 ± 0.0150 | 0.6507 ± 0.0077 | 0.6149 ± 0.0176 | 0.6787 ± 0.0102 | 0.6561 ± 0.0170 |

## Per-class test recall — train20

| Class | Real | VAE | DDPM | Oversample |
|---|---:|---:|---:|---:|
| No Defect | 0.5571 ± 0.4811 | 0.7477 ± 0.0204 | 0.6760 ± 0.0838 | 0.8531 ± 0.0854 |
| Spaghetti | 0.3725 ± 0.1118 | 0.4528 ± 0.0849 | 0.4033 ± 0.0458 | 0.4122 ± 0.0394 |
| Stringing | 0.1709 ± 0.1436 | 0.2284 ± 0.0720 | 0.2217 ± 0.0584 | 0.2267 ± 0.0566 |
| Warping | 0.3704 ± 0.0334 | 0.3287 ± 0.0694 | 0.3133 ± 0.0263 | 0.3951 ± 0.0495 |
| Layer Shifting | 0.7080 ± 0.0366 | 0.6253 ± 0.0528 | 0.6357 ± 0.1363 | 0.7183 ± 0.0323 |
| Under Extrusion | 0.4167 ± 0.0815 | 0.4152 ± 0.1250 | 0.3333 ± 0.0458 | 0.4333 ± 0.1446 |

## Confusion matrices

The following matrices are aggregated across the three seeds.
Values are mean cell counts, so they may be fractional.

### train20

**REAL**

![real confusion matrix](../figures/confusion_real_20.png)

**VAE**

![vae confusion matrix](../figures/confusion_vae_20.png)

**DDPM**

![ddpm confusion matrix](../figures/confusion_ddpm_20.png)

**OVERSAMPLE**

![oversample confusion matrix](../figures/confusion_oversample_20.png)

### train100

**REAL**

![real confusion matrix](../figures/confusion_real_100.png)

**VAE**

![vae confusion matrix](../figures/confusion_vae_100.png)

**DDPM**

![ddpm confusion matrix](../figures/confusion_ddpm_100.png)

**OVERSAMPLE**

![oversample confusion matrix](../figures/confusion_oversample_100.png)


## Test metric plots

### Macro-F1

![Test Macro-F1](../figures/classification_test_macro_f1.png)

### Balanced Accuracy

![Test Balanced Accuracy](../figures/classification_test_balanced_accuracy.png)

### Accuracy

![Test Accuracy](../figures/classification_test_accuracy.png)


## Interpretation

The comparison between synthetic augmentation and oversampling is essential. Oversampling controls for the effect of increasing the number of training examples without introducing generated images.

At train20, compare each generator against both the real-only baseline and the size-matched oversampling control. At train100, check whether the same effects persist when more real data is available.

Do not interpret small differences as statistically significant: only three seeds were used. These results are descriptive.

## Limitations

- Results are based on three random seeds.
- The test set was evaluated in the existing dedicated evaluation run; this aggregation script does not evaluate it again.
- Classification performance alone does not establish the visual quality or diversity of generated images.
- Duplicate checks may not detect all transformed or semantic duplicates.
