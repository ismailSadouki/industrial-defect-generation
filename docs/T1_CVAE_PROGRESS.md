# T1 — Conditional VAE: Implementation Progress

**Branch:** `feature/t1-cvae`

**Status:** CVAE foundation implemented; training pipeline skeleton created.
**Scope:** Day 1 — model architecture, loss functions, tests, configuration, and CLI.

---

## 1. Objective

Implement a Conditional Variational Autoencoder (CVAE) capable of generating synthetic 3D-printing defect images conditioned on their defect class.

The model receives:

- An RGB image \(x\in[-1,1]^{3\times64\times64}\).
- A class label \(y\in\{0,1,2,3,4,5\}\).

It learns a conditional latent distribution \(q_\phi(z\mid x,y)\) and a conditional image generator \(p_\theta(x\mid z,y)\).

The objective is to generate images belonging to a requested defect class while learning a structured latent representation.

## 2. Model formulation

### 2.1 Encoder

The encoder approximates the posterior:

\[
q_\phi(z\mid x,y)
=
\mathcal N\left(
z;\mu_\phi(x,y),
\operatorname{diag}(\sigma_\phi^2(x,y))
\right)
\]

It predicts two vectors:

\[
\mu_\phi(x,y)\in\mathbb R^{B\times128}
\]

\[
\log\sigma_\phi^2(x,y)\in\mathbb R^{B\times128}
\]

### 2.2 Reparameterization

To allow gradient-based optimization, sample the latent vector using:

\[
\epsilon\sim\mathcal N(0,I)
\]

\[
z=\mu+\exp\left(\frac12\log\sigma^2\right)\odot\epsilon
\]

The resulting latent tensor has shape:

\[
z\in\mathbb R^{B\times128}
\]

### 2.3 Decoder

The decoder models:

\[
p_\theta(x\mid z,y)
\]

It combines the latent vector with a learned class embedding, then reconstructs an RGB image:

\[
\hat{x}\in[-1,1]^{B\times3\times64\times64}
\]

The final activation is `Tanh`.

## 3. Architecture and tensor dimensions

### Input and conditioning

| Tensor | Shape |
|---|---|
| Input image | `(B, 3, 64, 64)` |
| Class labels | `(B,)` |
| One-hot labels | `(B, 6)` |
| Broadcast labels | `(B, 6, 64, 64)` |
| Encoder input after concatenation | `(B, 9, 64, 64)` |

### Encoder

Four convolutional blocks use:

- Kernel size: 4
- Stride: 2
- Padding: 1
- Batch normalization
- LeakyReLU with slope 0.2

| Operation | Output shape |
|---|---|
| Input | `(B, 9, 64, 64)` |
| Conv 9 → 32 | `(B, 32, 32, 32)` |
| Conv 32 → 64 | `(B, 64, 16, 16)` |
| Conv 64 → 128 | `(B, 128, 8, 8)` |
| Conv 128 → 256 | `(B, 256, 4, 4)` |
| Flatten | `(B, 4096)` |
| Linear 4096 → 1024 | `(B, 1024)` |
| Mean head | `(B, 128)` |
| Log-variance head | `(B, 128)` |

### Decoder

The decoder uses a learned class embedding:

\[
E\in\mathbb R^{6\times64}
\]

For a batch of labels:

\[
e_y=E[y]\in\mathbb R^{B\times64}
\]

Concatenating the latent vector and embedding gives:

\[
[z,e_y]\in\mathbb R^{B\times192}
\]

| Operation | Output shape |
|---|---|
| Latent and class embedding | `(B, 192)` |
| Linear 192 → 4096 | `(B, 4096)` |
| Reshape | `(B, 256, 4, 4)` |
| Transposed Conv 256 → 128 | `(B, 128, 8, 8)` |
| Transposed Conv 128 → 64 | `(B, 64, 16, 16)` |
| Transposed Conv 64 → 32 | `(B, 32, 32, 32)` |
| Final Transposed Conv 32 → 3 | `(B, 3, 64, 64)` |
| Tanh output | `(B, 3, 64, 64)` |

The transposed convolution blocks use kernel size 4, stride 2, and padding 1.

## 4. Loss functions

The training objective is based on the negative Evidence Lower Bound (negative ELBO):

\[
\mathcal L
=
\mathcal L_{\mathrm{reconstruction}}
+
\beta\mathcal L_{\mathrm{KL}}
\]

### 4.1 Reconstruction loss

The implementation uses summed squared error per image:

\[
\mathcal L_{\mathrm{reconstruction}}^{(i)}
=
\sum_{c,h,w}
(x_{c,h,w}^{(i)}-\hat{x}_{c,h,w}^{(i)})^2
\]

The result is one scalar per sample.

### 4.2 KL divergence

For a diagonal Gaussian posterior and standard normal prior:

\[
D_{\mathrm{KL}}
=
\frac12
\sum_j
\left(
\mu_j^2+\exp(\log\sigma_j^2)
-1-\log\sigma_j^2
\right)
\]

The result has shape `(B,)`.

### 4.3 Total loss

\[
\mathcal L
=
\frac1B
\sum_{i=1}^{B}
\left(
\mathcal L_{\mathrm{reconstruction}}^{(i)}
+
\beta\mathcal L_{\mathrm{KL}}^{(i)}
\right)
\]

The configuration specifies a KL warm-up:

- Maximum \(\beta=1.0\).
- Warm-up duration: 10 epochs.
- Intended progression from 0 to 1.

This allows the model to initially prioritize reconstruction before progressively increasing the regularization contribution.

## 5. Files implemented

### `models/vae.py`

Implemented:

- `ConditionalEncoder`
- `ConditionalDecoder`
- `reparameterize`
- `ConditionalVAE`
- `kl_divergence`
- `reconstruction_loss`
- `vae_loss`

### `tests/test_vae.py`

Created permanent tests for model shapes, output range, loss calculations, and gradient propagation.

### `configs/vae.yaml`

Created the initial CVAE configuration:

| Parameter | Value |
|---|---:|
| Number of classes | 6 |
| Latent dimension | 128 |
| Class embedding dimension | 64 |
| Image channels | 3 |
| Image size | 64 |
| Epochs | 200 |
| Batch size | 64 |
| Learning rate | 0.0002 |
| Maximum beta | 1.0 |
| Beta warm-up | 10 epochs |
| Gradient clipping | 1.0 |
| Mixed precision | Enabled in configuration |
| Number of workers | 0 |
| Optimizer | Adam |
| Weight decay | 0.0 |
| Seed | 42 |

The dataset paths and normalization settings still need to be checked against the shared data pipeline before actual training.

### `training/train_vae.py`

Created the initial command-line interface.

Supported arguments:

- `--config`: configuration file path.
- `--size`: dataset setting, either `20` or `100`; required.
- `--resume`: optional checkpoint path.

**Important:** This is currently a CLI/configuration skeleton. The actual training loop, checkpoint loading, validation, and checkpoint saving have not yet been implemented.

## 6. Tests and verification

### 6.1 Architecture tests

Verified:

- Encoder output dimensions.
- Decoder output dimensions.
- Decoder output range.
- Full CVAE forward-pass dimensions.

Observed full-model shapes:

```text
Input:          torch.Size([4, 3, 64, 64])
Reconstruction: torch.Size([4, 3, 64, 64])
Mu:             torch.Size([4, 128])
Logvar:         torch.Size([4, 128])
```

### 6.2 Gradient-flow test

Verified that gradients propagate through both the encoder and decoder.

Observed gradient magnitudes:

```text
Encoder gradient: 0.6322123408317566
Decoder gradient: 0.0321233868598938
Gradient flow test passed.
```

### 6.3 Loss-function tests

Verified:

- KL divergence is zero when the posterior equals the standard normal prior.
- KL divergence is nonnegative in the tested cases.
- Reconstruction loss is zero for identical inputs and reconstructions.
- Reconstruction loss matches a manual calculation.
- Total loss matches its reconstruction and KL components.

Observed example:

```text
Total loss:        24738.25
Reconstruction:    24687.552734375
KL:                101.39389038085938
```

The reconstruction value is summed over the image dimensions, so its magnitude is expected to be much larger than a per-pixel mean loss.

### 6.4 Permanent test suite

All 10 tests in `tests/test_vae.py` passed:

```text
test_encoder_shapes                  PASSED
test_decoder_shapes_and_range        PASSED
test_cvae_forward_shapes              PASSED
test_reparameterize_with_zero_noise   PASSED
test_kl_standard_normal_is_zero       PASSED
test_kl_is_nonnegative                PASSED
test_reconstruction_identity          PASSED
test_reconstruction_manual_value      PASSED
test_vae_loss_decomposition           PASSED
test_gradient_flow                    PASSED
```

### 6.5 CLI verification

The help command was tested:

```bash
python -m training.train_vae --help
```

Configuration loading for dataset size 20 was tested:

```bash
python -m training.train_vae --size 20
```

Observed:

```text
CVAE training configuration loaded.
Dataset size: 20
Epochs: 200
Batch size: 64
Resume checkpoint: None
```

The size-100 argument and optional resume argument were also tested:

```bash
python -m training.train_vae \
    --size 100 \
    --resume checkpoints/vae_size20/ckpt_last.pt
```

Observed:

```text
CVAE training configuration loaded.
Dataset size: 100
Epochs: 200
Batch size: 64
Resume checkpoint: checkpoints/vae_size20/ckpt_last.pt
```

This verifies argument parsing and configuration loading only. It does not verify checkpoint existence or restoration.

## 7. Git and integration status

Current working branch:

```text
feature/t1-cvae
```

The branch is based on the common project baseline. The T3 classifier implementation is on a separate branch and has not yet been merged into this branch.

The local dataset directory `data/` must remain untracked and must not be included in the T1 commit.

Before committing, run:

```bash
python -m pytest -q
git diff --check
git status --short
git diff --stat
```

Stage only the relevant T1 files after reviewing the results.

## 8. Remaining work

The following items are not yet complete:

1. Run the complete repository test suite on this branch.
2. Review and finalize the CVAE configuration against the shared dataset pipeline.
3. Implement the actual training and validation loops.
4. Implement checkpoint saving and restoration.
5. Add training metrics and validation monitoring.
6. Test whether the model can overfit a tiny batch.
7. Test conditional image generation for all six classes.
8. Benchmark training on the available GPU.
9. Train the model using both dataset settings: 20 and 100 images per class.
10. Evaluate generated samples and compare the results with the other generative models.

## 9. Current conclusion

The Day 1 CVAE foundation is implemented and its dedicated unit tests pass.

The encoder, decoder, latent sampling, loss functions, and basic command-line configuration are in place. The next major milestone is completing and validating the actual training pipeline before launching full experiments.
