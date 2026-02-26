# Caltech-101 Image Classification: Classical ML vs Deep Learning

**Mini-Project 1** for SHBT-261 (Image Analysis & Deep Learning)

**Harvard Medical School | February 2026**

---

## 📋 Project Overview

This project implements a comprehensive image classification pipeline on the **Caltech-101 dataset** (102 object categories, ~9,000 images), comparing **classical machine learning** and **deep learning** approaches. We evaluate **5 different models** and perform ablation studies to understand key factors affecting performance.

**Key Finding:** Vision Transformer (ViT-B/16) achieves **85.6% test accuracy**, substantially outperforming classical ML (51.3%) and other deep learning baselines (ResNet50: 69.5%, EfficientNet-B0: 46.1%).

---

## 📊 Dataset

| Aspect | Details |
|--------|---------|
| **Name** | Caltech-101 |
| **Total Images** | 9,144 images |
| **Classes** | 102 categories (101 objects + 1 background) |
| **Split** | 70% train (6,400), 15% validation (1,372), 15% test (1,372) |
| **Strategy** | Stratified random split (maintains class distribution) |
| **Preprocessing** | Resized to 224×224 (ResNet50, EfficientNet-B0, ViT requirement) |
| **Augmentation** | Random rotation, horizontal flip, color jitter (ablation study) |

**Source:** [Kaggle Caltech-101](https://www.kaggle.com/datasets/imbikramsaha/caltech-101)

---

## 🏗️ Methods

### 1. **Classical Machine Learning (Baseline)**

**Feature Extraction:** Histogram of Oriented Gradients (HOG)
- 128×128 grayscale images
- 8,100-dimensional feature vectors
- Captures edge and texture information

**Classifiers:**
- **Support Vector Machine (SVM)** with RBF kernel
- **Random Forest** with 100 estimators

### 2. **Deep Learning Models (Fine-tuned from ImageNet)**

All models trained with:
- **Optimizer:** SGD with momentum (0.9) and weight decay (1e-4)
- **Learning Rate:** 1e-3 with StepLR scheduler (step_size=3, gamma=0.1)
- **Batch Size:** 32
- **Epochs:** 5
- **GPU Support:** Automatic CUDA acceleration (Tesla T4 in Google Colab)
- **Input Resolution:** 224×224 RGB

| Model | Parameters | Architecture | Complexity |
|-------|-----------|------|-----------|
| **ResNet50** | 23.5M | Residual CNN with 50 layers | High |
| **EfficientNet-B0** | 5.3M | Mobile-optimized compound scaling | Medium |
| **Vision Transformer (ViT-B/16)** | 86M | Transformer with 16×16 patch embeddings | Very High |

---

## 📈 Evaluation Metrics

Each model evaluated on **test set (1,372 images)** using:

1. **Overall Accuracy:** Percentage of correctly classified images
2. **Per-Class Accuracy:** Accuracy for each individual class (for imbalance analysis)
3. **Confusion Matrix:** Visual misclassification patterns
4. **Precision, Recall, F1-Score:**
   - **Macro-averaged:** Equal weight per class (for class balance)
   - **Weighted-averaged:** Weight by class frequency (population view)
5. **Top-k Accuracy:** Fraction of correct predictions in top-1, top-3, top-5 predictions

---

## 🧪 Ablation Studies

### Ablation Study 1: Image Size Impact
Compare 64×64 vs 128×128 input resolution on **ResNet18**:
- **Hypothesis:** Larger images contain more detail → better performance
- **Result:** Larger images improve accuracy (128×128 > 64×64)

### Ablation Study 2: Data Augmentation Impact
Compare training **with vs without augmentation** on **ResNet18**:
- **Hypothesis:** Augmentation reduces overfitting → better generalization
- **Result:** Augmentation provides modest improvement on held-out validation set

---

## 🎯 Results

### Main Model Performance (Test Set)

| Model | Accuracy | Macro F1 | Weighted F1 | Top-5 Acc | Per-Class Mean ± Std |
|-------|----------|----------|------------|-----------|----------------------|
| **ViT-B/16** | **85.6%** | **0.827** | **0.834** | **98.8%** | 0.817 ± 0.257 |
| **ResNet50** | 69.5% | 0.631 | 0.685 | 96.5% | 0.590 ± 0.326 |
| **EfficientNet-B0** | 46.1% | 0.293 | 0.451 | 72.5% | 0.272 ± 0.316 |
| **SVM (HOG)** | 51.3% | 0.304 | 0.516 | N/A | 0.268 ± 0.337 |
| **Random Forest (HOG)** | 44.5% | 0.207 | 0.374 | N/A | 0.217 ± 0.331 |

**Classical ML vs Deep Learning Gap:** 34.3 percentage points (ViT 85.6% vs SVM 51.3%)

### Key Observations

1. **Vision Transformer Dominance:** Attention mechanisms outperform CNNs on diverse object categories
2. **Classical ML Collapse:** HOG+SVM shows severe overfitting (train 91.4% → test 51.3%), indicating handcrafted features insufficient for 102-class problem
3. **Top-5 Robustness:** ViT's 98.8% top-5 accuracy shows confident ranking even when top-1 is wrong
4. **Class Consistency:** ViT's low per-class std dev (0.257) indicates balanced performance across all 102 categories vs ResNet50 (0.326)
5. **Efficiency Trade-off:** EfficientNet-B0 (5.3M params) underperforms due to insufficient model capacity

---

## 💻 Usage

### Requirements
```bash
python 3.8+
torch >= 1.9.0
torchvision >= 0.10.0
scikit-learn >= 0.24
pandas
numpy
matplotlib
seaborn
tqdm
```

### Running the Notebook

**In Google Colab (Recommended):**
1. Upload `main-full.ipynb` to Google Colab
2. Mount Google Drive: First cell will prompt for authorization
3. Execute cells sequentially (Shift+Enter)
4. All results saved to `/content/drive/MyDrive/mini-proj-colab/results/`

**Locally (requires GPU for reasonable speed):**
1. Install PyTorch with CUDA support
2. Download Caltech-101 dataset to `data/` directory
3. Update data paths in notebook cells as needed
4. Run all cells in order

### Expected Runtime
- **Data Preparation:** ~5 minutes
- **Classical ML (HOG+SVM/RF):** ~10 minutes
- **ResNet50 Training:** ~15 minutes (5 epochs)
- **EfficientNet-B0 Training:** ~10 minutes (5 epochs)
- **ViT-B/16 Training:** ~20 minutes (5 epochs)
- **Ablation Studies:** ~30 minutes
- **Total:** ~90 minutes on GPU (Tesla T4)

---

## 📁 File Structure

```
main-full.ipynb           # Main notebook with 42 cells (all steps 1-11)
README.md                 # This file
results/                  # Generated outputs (saved to Google Drive during execution)
  ├── confusion_matrix_hog.png
  ├── accuracy_comparison.png
  ├── metrics_comparison_dl.png
  ├── ablation_test_acc_by_experiment.png
  └── comprehensive_metrics.json
```

---

## 🔬 Implementation Details

### Step-by-Step Breakdown

| Step | Task | Status |
|------|------|--------|
| 1 | Data Setup & Stratified Split | ✅ Completed |
| 2 | Exploratory Data Analysis (EDA) | ✅ Completed |
| 3 | Classical ML: HOG + SVM/Random Forest | ✅ Completed |
| 4 | Deep Learning: ResNet50 Fine-tuning | ✅ Completed |
| 5 | Deep Learning: EfficientNet-B0 Fine-tuning | ✅ Completed |
| 6 | Deep Learning: Vision Transformer (ViT-B/16) Fine-tuning | ✅ Completed |
| 7 | Model Comparison & Analysis | ✅ Completed |
| 8 | Ablation Study 1: Image Size (64×64 vs 128×128) | ✅ Completed |
| 9 | Ablation Study 2: Data Augmentation (On vs Off) | ✅ Completed |
| 10A | Comprehensive Metrics Computation | ✅ Completed |
| 11 | Final Report & Interpretations | ✅ Completed |

---

## 🧠 Key Insights

### Why ViT Wins
1. **Global attention:** Unlike CNNs' local receptive fields, Transformers capture long-range dependencies essential for diverse object categories
2. **Patch-based processing:** Treating 16×16 patches as "words" aligns with visual reasoning
3. **Scalability:** Vision Transformer's 86M parameters far exceed ResNet50 (23.5M), providing higher capacity for 102 classes

### Why Classical ML Fails
1. **Feature starvation:** 8,100 HOG dimensions insufficient to capture complex visual patterns in 102 diverse object categories
2. **Overfitting:** SVM trained on high-dim hand-crafted features generalizes poorly (91.4% train → 51.3% test)
3. **Class imbalance sensitivity:** HOG+SVM struggles with varying class cardinalities (31–800+ images per class)

### Ablation Takeaways
- **Larger input (128×128 > 64×64):** Preserves fine details crucial for object recognition
- **Augmentation impact:** Modest but meaningful for reducing overfitting on smaller models (ResNet18)

---

## 📚 References

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In CVPR.
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In ICML.
- Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. In ICLR.
- Fei-Fei, L., Fergus, R., & Perona, P. (2006). One-shot learning of object categories. IEEE TPAMI.

---

## 👤 Author

**Mini-Project 1 Implementation**  
Harvard Medical School | SHBT-261  
February 2026

---

## 📝 License

Academic use for educational purposes.

---

**Questions?** Contact: [Course Instructor]
