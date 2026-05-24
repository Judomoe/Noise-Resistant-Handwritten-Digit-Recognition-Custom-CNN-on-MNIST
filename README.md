# Noise-Resistant Digit Recognition System 🔢

A handwritten digit recognition system built to handle real-world, degraded inputs.
Unlike standard MNIST classifiers that fail on noisy images, this system combines a
**14-step preprocessing pipeline** with a **custom CNN** trained on both clean and
synthetically noisy data.

---

## Results

| Test Set | Accuracy | Precision | Recall | F1-Score |
|----------|----------|-----------|--------|----------|
| Clean | **99.61%** | 99.61% | 99.60% | 99.61% |
| Noisy | **98.72%** | 98.73% | 98.70% | 98.71% |

Only **0.89% degradation** under Gaussian noise, salt-and-pepper noise, and blur.
AUC ≈ 1.000 on both clean and noisy ROC curves.

---

## System Pipeline
Input Image
→ Preprocessing (14 steps)
→ CustomCNN Inference
→ Prediction Probabilities
→ Visual Report

---

## Preprocessing Pipeline (14 Steps)

| Step | What It Does |
|------|-------------|
| 1. Load & Validate | Read image and verify it can be opened |
| 2. Remove Alpha Channel | Composite transparent pixels onto white background |
| 3. Convert to Grayscale | Collapse RGB into single intensity channel |
| 4. Auto-Invert | Flip if digit is light-on-dark (MNIST expects dark-on-white) |
| 5. Denoise | Median blur + Non-Local Means (NLM) filtering |
| 6. CLAHE | Contrast Limited Adaptive Histogram Equalization |
| 7. Binarise (Otsu) | Auto-threshold into pure black and white |
| 8. Morphological Cleaning | Keep largest connected component; close gaps |
| 9. Fill Small Holes | Remove minor holes while preserving '0', '6', '8', '9' |
| 10. Crop to Bounding Box | Trim tightly to digit with small margin |
| 11. Resize to 28×28 | Scale into 20×20 inner box matching MNIST layout |
| 12. Repair Thin Strokes | Mild dilation to restore strokes lost in downscaling |
| 13. Centre by Mass | Shift digit so centre of mass is at image centre |
| 14. Normalise | Divide by 255 → floats in [0.0, 1.0] |

---

## CustomCNN Architecture

| Layer | Function |
|-------|---------|
| Conv Block 1 | Low-level edges, stroke endings, local patterns |
| Max Pool 1 | Reduce spatial size, keep strongest responses |
| Conv Block 2 | Curves, corners, intersections |
| Max Pool 2 | Further reduction, translation tolerance |
| Conv Block 3 | High-level digit structures |
| Flatten | Convert spatial features to vector |
| Fully Connected 1 | Feature combination + Dropout regularization |
| FC2 Output | 10 raw scores (one per digit class) |

---

## Training Setup

- **Dataset:** MNIST (60,000 train / 10,000 test) + synthetic noisy test set
- **Noise types:** Gaussian noise, salt-and-pepper noise, blur
- **Optimizer:** Adam (lr=0.001, weight decay)
- **Loss:** CrossEntropyLoss (with logits)
- **Schedule:** Cosine learning rate decay
- **Epochs:** 10 | **Batch size:** mini-batch
- **Best model:** selected by validation accuracy

---

## Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score, Specificity
- Confusion Matrix (clean + noisy)
- ROC Curves with AUC (one-vs-rest, all 10 classes)

---

## Tech Stack
- Python, PyTorch
- OpenCV (preprocessing pipeline)
- NumPy, Matplotlib
- scikit-learn (metrics)

---

## How to Run
```bash
pip install torch torchvision opencv-python numpy matplotlib scikit-learn
python train.py        # Train the model
python predict.py --image your_digit.png  # Run inference on an image
```

---

## Future Improvements
- Add rotation, perspective distortion, and motion blur augmentation
- Collect a real-world test set (phone photos, screenshots, scanned notes)
- Auto preprocessing-mode selector based on image quality
- Extend to multi-digit number recognition with segmentation
- Package as a REST API or web service
