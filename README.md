# Food Freshness Detection Model Project

An organized, modular Python package and Google Colab workflow using **TensorFlow/Keras** to detect whether food items (fruits and vegetables) are **Fresh** or **Rotten**.

This system is designed to benefit:
* **Households**: Reducing domestic food waste.
* **Grocery Stores**: Automating shelf-level freshness auditing.
* **NGOs**: Quickly sorting food donations.

---

## 📂 Project Structure

```
Food-Freshness-Detection/
├── food_freshness/              # Core python package source code
│   ├── __init__.py              # Exposes library API
│   ├── dataset.py               # Dataset ingestion, augmentation and tf.data pipelines
│   ├── model.py                 # Transfer Learning setup (MobileNetV2 based)
│   ├── train.py                 # Training loops, callback configs, and plotting
│   └── predict.py               # Single-image inference and visualizer
├── notebooks/
│   └── Food_Freshness_Training.ipynb  # Google Colab-ready Jupyter notebook
├── requirements.txt             # Project requirements
├── setup.py                     # Installs food_freshness package
└── README.md                    # Project documentation
```

---

## 🛠️ Getting Started

### 1. Installation

#### Local Setup
To set up this project locally, clone this repository and install it in editable mode:
```bash
git clone <your-repository-url>
cd Food-Freshness-Detection
pip install -e .
```

#### Google Colab Setup
Upload this project folder to your Google Drive (e.g. under `My Drive/Food-Freshness-Detection`). Then inside Google Colab, mount Google Drive and run:
```python
%cd /content/drive/MyDrive/Food-Freshness-Detection
!pip install -e .
```

### 2. Dataset Preparation
The dataset loader is highly flexible and accepts two directory layouts:

#### Layout A: Auto-split Directory (Recommended)
Place all your images under the class subdirectories. The data pipeline will automatically split these into `80% train` and `20% validation` sets.
```
dataset/
├── fresh/
│   ├── img1.jpg
│   └── img2.jpg
└── rotten/
    ├── img3.jpg
    └── img4.jpg
```

#### Layout B: Pre-split Directories
If you have already partitioned your dataset:
```
dataset/
├── train/
│   ├── fresh/
│   └── rotten/
└── val/
    ├── fresh/
    └── rotten/
```

---

## 🧠 Model Architecture & Training Strategy

To ensure high accuracy with relatively small datasets and lower training time, the project uses **Transfer Learning**:

1. **Feature Extractor**: We use a pre-trained **MobileNetV2** model (with weights from ImageNet). It is extremely lightweight, fast, and optimized for mobile or edge deployment.
2. **Preprocessing**: The model prepends a dynamic data augmentation pipeline (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`) and Rescaling layer (mapping `[0, 255]` pixel ranges to `[-1, 1]`).
3. **Training Phase 1**: Freeze the base network layers and train only the dense classification head for standard convergence.
4. **Training Phase 2 (Fine-Tuning)**: Unfreeze the top layers of MobileNetV2 (from layer 100 onwards) and train at a very low learning rate (`1e-5`) to specialize features for food texture, mold, and discoloration detection.

---

## 🔮 Running Inference

Once the model is trained and saved, you can run predictions on any custom image:

```python
import food_freshness as ff

# Load saved model
model = ff.predict.load_saved_model("models/food_freshness_mobilenet_final.keras")

# Run inference
pred_class, confidence, prob_dict = ff.predict_image(
    model=model,
    image_path="test_apple.jpg"
)

# Plot interactive results
ff.predict.plot_prediction("test_apple.jpg", pred_class, confidence, prob_dict)
```

The prediction visualizer will plot the test image side-by-side with a horizontal bar chart showing the confidence percentages for each class (`fresh` vs. `rotten`).
