# 🌿 Active Learning for Plant Species Classification (MobileViT V2)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fhiqi/active-learning-mobilevit-v2/blob/main/active_learning_unified_colab.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An **Active Learning** framework for plant species image classification with **MobileViT V2** as the backbone. The system iteratively selects the most informative images from an unlabeled pool, so a strong classifier can be trained with fewer labeled samples.

This repository contains the code and experiments of my undergraduate thesis (Informatics, Institut Teknologi Kalimantan): _Active Learning with Prediction Probability Based Selection Strategy for Plant Classification at Balikpapan Botanical Garden using MobileViT V2_.

---

## 📋 Table of Contents

- [Motivation](#-motivation)
- [Key Results](#-key-results)
- [How It Works](#-how-it-works)
- [Sampling Strategies](#-sampling-strategies)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Usage](#-usage)
- [Configuration](#-configuration)
- [Results](#-results)
- [Limitations and Future Work](#-limitations-and-future-work)
- [Project Structure](#-project-structure)
- [Citation](#-citation)
- [Acknowledgements](#-acknowledgements)
- [License](#-license)
- [Contact](#-contact)

---

## 🎯 Motivation

Identifying plant species at Balikpapan Botanical Garden is done manually and is limited by the number of taxonomy experts, slow validation, and high operational cost. Deep learning can automate identification, but it needs large labeled datasets, and labeling plant images requires expert time.

Active learning reduces this cost by asking for labels only on the samples that help the model most. This project studies how well that idea works with a lightweight, mobile-friendly model (MobileViT V2) on a 52-species plant dataset.

---

## 🏆 Key Results

Highest test **F1-Score** per AL batch size, with the amount of labeled data (out of 3,120 training images) at which it was reached:

| AL batch size | Best strategy          | F1-Score  | Labeled data |
| ------------- | ---------------------- | --------- | ------------ |
| 16            | Hybrid                 | **0.820** | 2,000        |
| 32            | Hybrid                 | **0.818** | 2,144        |
| 64            | Prediction Probability | **0.815** | 1,888        |
| 128           | Random                 | **0.827** | 3,040        |

- With small and medium AL batch sizes (16 and 32), informativeness-based selection reached equal or higher F1 than random sampling using about **31–41% fewer labeled samples** (see [Label efficiency](#label-efficiency)).
- With a large AL batch size (128), the advantage of informative selection disappears and random sampling performs best.
- AL batch size is an important design choice: it changes the number of iterations, how fast labeled data grows, and how effective the selection is.

---

## ⚙️ How It Works

1. **Split** the training data into a labeled seed set (40%) and an unlabeled pool (60%).
2. **Train** MobileViT V2 on the current labeled set.
3. **Predict** on the unlabeled pool and convert logits to class probabilities with softmax.
4. **Select** a batch of samples with the chosen strategy.
5. **Simulate labeling** by moving the selected samples (with their ground-truth labels) to the labeled set.
6. **Evaluate** on a fixed test set, record metrics, and repeat until the pool is empty.

Iteration 1 trains on the seed set alone, so the labeled data at iteration _k_ is `seed_size + (k - 1) × AL_BATCH_SIZE`.

```
┌─────────────────────────────────────────────────────┐
│                  Active Learning Loop                │
│                                                     │
│  ┌──────────┐    ┌──────────────┐    ┌───────────┐  │
│  │ Labeled   │───>│  Train Model │───>│ Evaluate  │  │
│  │ Set       │    │ (MobileViT   │    │ on Test   │  │
│  │           │    │  V2)         │    │ Set       │  │
│  └──────────┘    └──────────────┘    └───────────┘  │
│       ▲                                     │       │
│       │                                     ▼       │
│  ┌──────────┐    ┌──────────────┐    ┌───────────┐  │
│  │ Move to   │<──│   Sampling   │<──│ Unlabeled │  │
│  │ Labeled   │    │  Strategy    │    │ Pool      │  │
│  └──────────┘    └──────────────┘    └───────────┘  │
└─────────────────────────────────────────────────────┘
```

**Model:** [MobileViT V2](https://arxiv.org/abs/2206.02680) (`mobilevitv2_100` from `timm`, ImageNet-pretrained), a lightweight vision model that combines CNN and Transformer ideas.

**Features**

- 3 sampling strategies: Prediction Probability, Random, and Hybrid
- Configurable AL batch size (16, 32, 64, or 128 samples per iteration)
- Stratified split of the initial labeled set and unlabeled pool
- Accuracy, Precision, Recall, and F1-Score logged at every iteration (F1-Score is the main metric)
- Automatic learning-curve plots and CSV logs
- Model checkpoint saved with its configuration
- Runs on Google Colab with GPU

---

## 🎯 Sampling Strategies

### 1. Prediction Probability-based Selection (`prediction_probability`)

Selects the samples the model is **least confident** about:

$$\text{score} = \frac{1 - \max(\text{softmax}(x))}{\max(\text{softmax}(x))}$$

Samples with the highest score (lowest confidence) are selected first.

### 2. Random Sampling (`random`)

Selects samples uniformly at random. This is the baseline.

### 3. Hybrid Sampling (`hybrid`)

Splits each batch in half: **50%** chosen by Prediction Probability (exploitation of hard samples) and **50%** chosen randomly (exploration of diverse samples).

---

## 🗂️ Dataset

Experiments use the **BBG52** dataset, a secondary dataset of plant images from the Balikpapan Botanical Garden collection.

| Item                       | Value                             |
| -------------------------- | --------------------------------- |
| Species (classes)          | 52                                |
| Total images               | 5,200 (balanced, 100 per species) |
| Train / test split         | 60% (3,120) / 40% (2,080)         |
| Seed set (initial labeled) | 40% of train (1,248)              |
| Unlabeled pool             | 60% of train (1,872)              |

Active learning is applied to the training set only. The test set stays fixed and is used for evaluation at every iteration, so all scenarios are compared under the same conditions.

Organize the dataset like this:

```
Dataset Manual/
├── train/
│   ├── species_1/
│   │   ├── image_001.jpg
│   │   └── ...
│   ├── species_2/
│   └── species_n/
└── test/
    ├── species_1/
    ├── species_2/
    └── species_n/
```

> Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`

---

## 🔧 Installation

### Google Colab (recommended)

1. Open the notebook with the badge at the top of this page.
2. Select a GPU runtime.
3. The notebook installs the required packages (`timm`, `tqdm`).

### Local

```bash
git clone https://github.com/fhiqi/active-learning-mobilevit-v2.git
cd active-learning-mobilevit-v2

python -m venv venv
source venv/bin/activate      # Linux / macOS
# venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended. Training is repeated at every active-learning iteration.

---

## 🚀 Usage

1. Open `active_learning_unified_colab.ipynb` in Google Colab.
2. Mount Google Drive (Cell 2).
3. Edit the `Config` class (Cell 4):
   - `SAMPLING_METHOD`: `"prediction_probability"`, `"random"`, or `"hybrid"`
   - `AL_BATCH_SIZE`: `16`, `32`, `64`, or `128`
   - `DATASET_PATH`: location of the dataset on Google Drive
4. Run all cells in order.

```python
class Config:
    SAMPLING_METHOD = "prediction_probability"  # "prediction_probability" | "random" | "hybrid"
    AL_BATCH_SIZE = 16                          # 16 | 32 | 64 | 128
    DATASET_PATH = "/content/drive/MyDrive/Dataset Manual"

    MODEL_NAME = "mobilevitv2_100"
    IMAGE_SIZE = 256
    PRETRAINED = True

    BATCH_SIZE = 32
    LEARNING_RATE = 0.0001
    EPOCHS_PER_ITER = 10
    INITIAL_RATIO = 0.4
```

Results are written to a folder named after the strategy and batch size:

```
Active_Learning_Result/
├── Prediction_Probability/
│   ├── Batch_16/
│   └── ...
├── Random/
└── Hybrid/
```

Each experiment folder contains `active_learning_{method}_log.csv` (metrics per iteration), `final_model_{method}.pth` (checkpoint), and `learning_curve_{method}.png`.

---

## ⚙️ Configuration

| Parameter         | Default                    | Description                                          |
| ----------------- | -------------------------- | ---------------------------------------------------- |
| `SAMPLING_METHOD` | `"prediction_probability"` | Sampling strategy                                    |
| `AL_BATCH_SIZE`   | `16`                       | Samples selected per AL iteration                    |
| `INITIAL_RATIO`   | `0.4`                      | Fraction of training data in the initial labeled set |
| `EPOCHS_PER_ITER` | `10`                       | Training epochs per AL iteration                     |
| `MODEL_NAME`      | `"mobilevitv2_100"`        | Architecture from `timm`                             |
| `IMAGE_SIZE`      | `256`                      | Input resolution (256 × 256)                         |
| `BATCH_SIZE`      | `32`                       | Training batch size                                  |
| `LEARNING_RATE`   | `0.0001`                   | Optimizer learning rate                              |
| `WEIGHT_DECAY`    | `1e-5`                     | Weight decay                                         |
| `SEED`            | `42`                       | Random seed                                          |

**Training setup:** AdamW optimizer with cosine annealing learning-rate schedule, ImageNet normalization, and data augmentation (random horizontal flip, rotation ±15°, color jitter). The training parameters are kept constant across all scenarios, so differences in performance come from the selection strategy and the AL batch size only.

---

## 📊 Results

### Best F1-Score per scenario

Each cell shows the highest F1-Score on the test set, with the number of labeled samples in parentheses. The best result per row is in bold.

| AL batch size | Prediction Probability | Random            | Hybrid            |
| ------------- | ---------------------- | ----------------- | ----------------- |
| 16            | 0.806 (1,936)          | 0.758 (3,040)     | **0.820 (2,000)** |
| 32            | 0.815 (1,824)          | 0.802 (3,104)     | **0.818 (2,144)** |
| 64            | **0.815 (1,888)**      | 0.812 (2,912)     | 0.806 (1,824)     |
| 128           | 0.801 (2,272)          | **0.827 (3,040)** | 0.793 (2,144)     |

### Label efficiency

Labeled data needed to reach each strategy's best F1, compared with Random Sampling at the same AL batch size (calculated from the table above):

| AL batch size | Strategy               | F1 (vs. Random) | Labeled data (vs. Random) | Fewer labels |
| ------------- | ---------------------- | --------------- | ------------------------- | ------------ |
| 16            | Hybrid                 | 0.820 vs 0.758  | 2,000 vs 3,040            | ≈ 34%        |
| 32            | Prediction Probability | 0.815 vs 0.802  | 1,824 vs 3,104            | ≈ 41%        |
| 32            | Hybrid                 | 0.818 vs 0.802  | 2,144 vs 3,104            | ≈ 31%        |
| 64            | Prediction Probability | 0.815 vs 0.812  | 1,888 vs 2,912            | ≈ 35%        |

At AL batch size 128, Random Sampling reached the highest F1 (0.827), so no label saving was observed there. This comparison uses each strategy's peak F1 and the labeled-set size at that peak, not the number of labels needed to reach an identical F1.

### Learning curves

F1-Score per iteration for each AL batch size (Prediction Probability, Random, Hybrid):

| Batch size 16                                                       | Batch size 32                                                       |
| ------------------------------------------------------------------- | ------------------------------------------------------------------- |
| ![Learning curve, batch size 16](images/learning_curve_batch16.png) | ![Learning curve, batch size 32](images/learning_curve_batch32.png) |

| Batch size 64                                                       | Batch size 128                                                        |
| ------------------------------------------------------------------- | --------------------------------------------------------------------- |
| ![Learning curve, batch size 64](images/learning_curve_batch64.png) | ![Learning curve, batch size 128](images/learning_curve_batch128.png) |

**Observations**

- Hybrid Sampling is the most stable strategy at small batch sizes and reaches the highest F1 at batch sizes 16 and 32.
- Prediction Probability-based selection improves fastest early in the run and is best at batch size 64, but its curve declines in the late iterations.
- Random Sampling improves more slowly but steadily, and wins at batch size 128, where each iteration adds many samples at once.

---

## ⚠️ Limitations and Future Work

**Limitations**

- The reported F1-Score is the highest value on the test set across iterations. There is no separate validation set, so these numbers are likely slightly optimistic.
- Labeling is simulated with ground-truth labels, so real annotation cost and label noise are not modeled.
- The dataset is balanced and covers 52 species from a single botanical garden.
- Differences between strategies at some batch sizes are small (for example, 0.815 vs 0.812 at batch size 64).

**Future work**

- Other strategies: entropy sampling, diversity sampling, core-set selection, or methods that balance uncertainty and diversity.
- Class imbalance, which is common in real collection data (class-weighted loss, oversampling, imbalance-aware selection).
- A separate validation set for model selection, and repeated runs with different seeds.
- Deploying the lightweight model in a mobile app for field plant identification.

---

## 📁 Project Structure

```
active-learning-mobilevit-v2/
├── active_learning_unified_colab.ipynb   # Main notebook (unified version)
├── images/                               # Learning curves used in this README
│   ├── learning_curve_batch16.png
│   ├── learning_curve_batch32.png
│   ├── learning_curve_batch64.png
│   └── learning_curve_batch128.png
├── requirements.txt                      # Python dependencies
├── README.md
├── LICENSE                               # MIT License
└── .gitignore
```

---

## 📝 Citation

If you use this code or results, please cite:

```bibtex
@thesis{assddiq2026activelearning,
  author  = {As-Sddiq, Fhiqi Maulana},
  title   = {Active Learning with Prediction Probability Based Selection Strategy for Plant Classification at Balikpapan Botanical Garden using MobileViT V2},
  school  = {Institut Teknologi Kalimantan},
  year    = {2026},
  type    = {Undergraduate thesis}
}
```

---

## 🙏 Acknowledgements

Thesis supervisors: Gusti Ahmad Fanshuri Alfarisy, S.Kom., M.Kom., Ph.D. and Rizal Kusuma Putra, M.T. Plant images are from the Balikpapan Botanical Garden collection (BBG52 dataset).

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 📧 Contact

Fhiqi Maulana As-Sddiq: [GitHub @fhiqi](https://github.com/fhiqi)
