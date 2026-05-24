# Smart Noise Pipeline 🔬

A fully automated three-stage image processing pipeline:
Noisy Image
→ Stage 1: Mathematical Noise Classifier  (identifies 1 of 9 noise types)
→ Stage 2: Adaptive Denoising Router      (noise-specific filter chain)
→ Stage 3: CNN Person Classifier          (Person / No Person)

> **Key insight:** The wrong filter actively worsens image quality.
> Correct noise identification must precede denoising — and denoising
> quality directly controls CNN classification accuracy.

---

## Dataset
**9 Classes Noisy Image Dataset** (Kaggle: dibakarsil/9-classes-noisy-image-dataset)

| Category | Noise Types |
|----------|------------|
| Additive | Gaussian, Uniform, Erlang (Gamma) |
| Multiplicative | Speckle, Rayleigh, Lognormal, Exponential |
| Impulse | Salt & Pepper |
| Signal-Dependent | Poisson |

Person labels were applied manually via a custom interactive notebook widget
and propagated across all 9 noise-type copies of each base image.

---

## Stage 1 — Mathematical Noise Classifier

Identifies the noise type using **pure signal processing — no machine learning**.

### Feature Extraction
A 7×7 Gaussian blur (σ=1.5) produces a clean approximation; subtracting it
gives the **noise residual**. Eight features are computed from this residual:

| Feature | What It Captures |
|---------|-----------------|
| Skewness (sk) | Left/right asymmetry of noise distribution |
| Kurtosis (ku) | Tail heaviness — how "spiky" the distribution is |
| Log-Variance Ratio (lv) | Whether noise is multiplicative (lv < 0.8) |
| Local Corr Mean (cm) | Whether noise scales with brightness → Poisson |
| Local Corr Mean² (cs) | Whether noise scales with mean² → Speckle |
| HF Ratio (hf) | High-frequency impulse signature (S&P → hf > 0.88) |
| Bimodality (bi) | Extreme pixel clustering — unique S&P signature |
| Noise σ | Overall noise magnitude |

### Classification Algorithm
1. Extract all 8 features from the residual
2. Compute weighted Euclidean distance to 9 manually constructed noise prototypes
3. Apply domain-specific refinement rules (e.g. Erlang vs Rayleigh disambiguation)
4. Salt & Pepper hard override: if `bi > 0.12` AND `hf > 0.95` → always S&P

---

## Stage 2 — Adaptive Denoising Router

Five filter pipelines, each mathematically matched to its noise type:

### Salt & Pepper — Severity-Aware 3-Tier System

| Tier | Bimodality | Filter Chain |
|------|-----------|-------------|
| Mild | bi < 0.05 | Median(3×3) → NLM → Bilateral → CLAHE → Unsharp |
| Moderate | 0.05–0.15 | Median(3×3) → Bilateral → CLAHE → Unsharp |
| Heavy | bi ≥ 0.15 | Median(5×5) → NLM → CLAHE → Unsharp |

### Gaussian
`NLM → Bilateral → CLAHE → Unsharp`

### Multiplicative (Speckle, Rayleigh, Lognormal, Exponential, Erlang)
`Log-Domain Transform → Gaussian Smooth → Exponentiate → NLM → Bilateral → CLAHE → Unsharp`

### Poisson
`Anscombe Transform → NLM → Inverse Anscombe → Bilateral → CLAHE → Unsharp`

### Uniform
`Wiener Filter → NLM → CLAHE → Unsharp`

> **Why Unsharp Masking is non-optional:** It restores the high-frequency
> edge detail that the CNN depends on. Without it, the classifier receives
> a smooth featureless image and fails regardless of denoising quality.

---

## Stage 3 — CNN Person Classifier

Custom lightweight binary CNN trained from scratch on 128×128 denoised images.
**No transfer learning** — optimized specifically for post-denoising input.

### Architecture
Input (128×128×3)
→ Conv Blocks (edge/texture → curves → silhouettes)
→ Max Pooling (spatial reduction + translation invariance)
→ Global Average Pooling (compact 1D vector, prevents overfitting)
→ Dense + L2 Regularization + Dropout
→ Output: Sigmoid → P(person)

### Training Setup
- **Augmentation:** horizontal flips, rotations, zooms (ImageDataGenerator)
- **Early Stopping:** halts when validation loss stagnates
- **ReduceLROnPlateau:** decays learning rate when accuracy plateaus
- **Model Checkpointing:** saves best validation accuracy weights only

---

## Key Lessons Learned

- Noise type identification must precede denoising — wrong filter = worse image
- Salt & Pepper requires non-linear filters; any linear smoother spreads impulses
- Bimodality score is the most reliable S&P indicator (pixels at exact 0 or 255)
- Filter aggressiveness must scale with noise severity — fixed params fail
- Unsharp masking after denoising is essential, not optional
- Denoising PSNR directly controls CNN classification accuracy

---

## Tech Stack
- Python, OpenCV
- NumPy, SciPy (signal processing & feature extraction)
- TensorFlow / Keras (CNN training)
- Matplotlib (visual comparison & residual heatmaps)

## How to Run
```bash
pip install opencv-python numpy scipy tensorflow matplotlib
jupyter notebook Smart_Noise_Pipeline.ipynb
```
