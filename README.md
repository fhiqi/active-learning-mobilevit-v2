# 🌿 Active Learning System for Plant Species Classification

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An **Active Learning** framework for plant species image classification using **MobileViT V2** as the backbone model. This system iteratively selects the most informative samples from an unlabeled pool, reducing the need for manual labeling while maximizing model performance.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Features](#-features)
- [Dataset Structure](#-dataset-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Configuration](#-configuration)
- [Sampling Strategies](#-sampling-strategies)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [License](#-license)

---

## 🔍 Overview

This project implements an **Active Learning** pipeline that:

1. **Splits** training data into labeled (initial pool) and unlabeled subsets
2. **Trains** a MobileViT V2 model on the initial labeled data
3. **Selects** the most informative samples from the unlabeled pool using a chosen sampling strategy
4. **Adds** selected samples to the labeled pool
5. **Retrains** the model on the newly acquired data
6. **Repeats** until all data is labeled

This approach simulates a real-world scenario where labeling is expensive, and we want to prioritize labeling the most useful samples first.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Active Learning Loop                │
│                                                     │
│  ┌──────────┐    ┌──────────────┐    ┌───────────┐  │
│  │ Labeled   │───>│  Train Model │───>│ Evaluate  │  │
│  │ Pool      │    │ (MobileViT   │    │ on Test   │  │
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

**Model**: [MobileViT V2](https://arxiv.org/abs/2206.02680) — a lightweight, mobile-friendly vision transformer that combines the strengths of CNNs and Transformers.

---

## ✨ Features

- **3 Sampling Strategies**: Prediction Probability, Random, and Hybrid
- **Configurable Batch Sizes**: 16, 32, 64, or 128 samples per AL iteration
- **Automatic Result Saving**: Results path auto-generated based on method and batch size
- **Stratified Initial Split**: Maintains class distribution in labeled/unlabeled pools
- **Comprehensive Metrics**: Accuracy, Precision, Recall, and F1-Score tracked per iteration
- **Learning Curve Visualization**: Automatic plotting of metrics over iterations
- **Model Checkpointing**: Final model saved with full configuration metadata
- **Google Colab Ready**: Designed to run seamlessly on Google Colab with GPU support

---

## 📁 Dataset Structure

Organize your plant species dataset in the following folder structure:

```
Dataset Manual/
├── train/
│   ├── species_1/
│   │   ├── image_001.jpg
│   │   ├── image_002.jpg
│   │   └── ...
│   ├── species_2/
│   │   ├── image_001.jpg
│   │   └── ...
│   └── species_n/
│       └── ...
└── test/
    ├── species_1/
    │   └── ...
    ├── species_2/
    │   └── ...
    └── species_n/
        └── ...
```

> **Note**: Supported image formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`

---

## ⚙️ Installation

### Running on Google Colab (Recommended)

1. Upload the notebook to Google Colab
2. The notebook will automatically install required dependencies:

```bash
pip install timm
pip install tqdm
```

### Running Locally

```bash
# Clone the repository
git clone https://github.com/<your-username>/active-learning-mobilevit-v2.git
cd active-learning-mobilevit-v2

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Quick Start (Google Colab)

1. Open `active_learning_unified_colab.ipynb` in Google Colab
2. Mount your Google Drive (Cell 2)
3. Configure the settings in Cell 4:
   - Set `SAMPLING_METHOD` to your desired strategy
   - Set `AL_BATCH_SIZE` to your desired batch size
   - Set `DATASET_PATH` to your dataset location on Google Drive
4. Run all cells sequentially

### Configuration Example

```python
class Config:
    # Choose sampling method
    SAMPLING_METHOD = "prediction_probability"  # Options: "prediction_probability", "random", "hybrid"
    
    # Choose AL batch size
    AL_BATCH_SIZE = 16  # Options: 16, 32, 64, 128
    
    # Dataset path (Google Drive)
    DATASET_PATH = "/content/drive/MyDrive/Dataset Manual"
    
    # Model settings
    MODEL_NAME = "mobilevitv2_100"
    IMAGE_SIZE = 256
    PRETRAINED = True
    
    # Training settings
    BATCH_SIZE = 32
    LEARNING_RATE = 0.0001
    EPOCHS_PER_ITER = 10
    INITIAL_RATIO = 0.4  # 40% initial labeled data
```

---

## ⚙️ Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SAMPLING_METHOD` | `"prediction_probability"` | Sampling strategy to use |
| `AL_BATCH_SIZE` | `16` | Number of samples to select per AL iteration |
| `INITIAL_RATIO` | `0.4` | Fraction of training data initially labeled |
| `EPOCHS_PER_ITER` | `10` | Training epochs per AL iteration |
| `MODEL_NAME` | `"mobilevitv2_100"` | Model architecture from `timm` |
| `IMAGE_SIZE` | `256` | Input image resolution |
| `BATCH_SIZE` | `32` | Training batch size |
| `LEARNING_RATE` | `0.0001` | Adam optimizer learning rate |
| `WEIGHT_DECAY` | `1e-5` | L2 regularization |
| `SEED` | `42` | Random seed for reproducibility |

---

## 🎯 Sampling Strategies

### 1. Prediction Probability Sampling (`prediction_probability`)

Selects samples where the model is **least confident** in its predictions.

**Score formula:**

$$\text{score} = \frac{1 - \max(\text{softmax}(x))}{\max(\text{softmax}(x))}$$

Samples with the **highest scores** (lowest confidence) are selected, as they are expected to be the most informative for the model.

### 2. Random Sampling (`random`)

Selects samples **randomly** from the unlabeled pool. Serves as a baseline to compare against more sophisticated strategies.

### 3. Hybrid Sampling (`hybrid`)

Combines both strategies:
- **50%** of samples selected via Prediction Probability (most uncertain)
- **50%** of samples selected randomly

This balances **exploitation** (targeting uncertain samples) with **exploration** (maintaining diversity).

---

## 📊 Results

Results are automatically saved to:

```
Active_Learning_Result/
├── Prediction_Probability/
│   ├── Batch_16/
│   ├── Batch_32/
│   ├── Batch_64/
│   └── Batch_128/
├── Random/
│   ├── Batch_16/
│   └── ...
└── Hybrid/
    ├── Batch_16/
    └── ...
```

Each experiment folder contains:
- `active_learning_{method}_log.csv` — Metrics log for each AL iteration
- `final_model_{method}.pth` — Final trained model checkpoint
- `learning_curve_{method}.png` — Visualization of learning curves

### Metrics Tracked

| Metric | Description |
|--------|-------------|
| Accuracy | Overall classification accuracy |
| Precision | Macro-averaged precision |
| Recall | Macro-averaged recall |
| F1-Score | Macro-averaged F1 score |

---

## 📂 Project Structure

```
active-learning-mobilevit-v2/
├── active_learning_unified_colab.ipynb   # Main notebook (unified version)
├── requirements.txt                       # Python dependencies
├── README.md                              # This file
├── LICENSE                                # MIT License
└── .gitignore                             # Git ignore rules
```

---

## 🛠️ Technical Details

- **Framework**: PyTorch + timm (PyTorch Image Models)
- **Model**: MobileViT V2 (`mobilevitv2_100`) with pretrained ImageNet weights
- **Optimizer**: Adam with Cosine Annealing LR scheduler
- **Data Augmentation**: Random horizontal flip, rotation (±15°), color jitter
- **Normalization**: ImageNet mean/std normalization
- **Stratified Split**: Initial labeled/unlabeled split preserves class distribution

---

## 📝 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📧 Contact

For questions or suggestions, please open an issue on this repository.
