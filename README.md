# ASD Detection with EfficientNet-B4 (PyTorch)

_A deep learning–powered system for Autism Spectrum Disorder (ASD) detection from facial images, featuring a full training–to–deployment pipeline._

---

## 🚀 Overview

This project implements an **end-to-end computer vision pipeline** for ASD detection using facial images:

- **Model**: EfficientNet-B4 fine-tuned in **PyTorch**
- **Serving**: Production-style **Flask** web API + rich web UI
- **Interfaces**:
  - Web app for image upload and analysis
  - CLI tool for batch / offline analysis
- **Pipeline**:
  - Data splitting into train/validation/test
  - GPU-optimized training (RTX-class GPUs)
  - Comprehensive evaluation and failure analysis
  - Final performance summary and deployment-ready artifacts

The repository is designed to be **resume-ready** and **GitHub-friendly**, showcasing skills in deep learning, MLOps-style structure, and production deployment.

---

## ✨ Key Features

- **Deep Learning Model**
  - EfficientNet-B4 backbone (`timm`) with a custom classification head
  - Binary classification: `ASD` vs `TD` (Typically Developing)
  - Transfer learning with ImageNet pretraining
  - GPU-aware training loop optimized for limited VRAM

- **Training Pipeline (`pytorch_train.py`)**
  - Custom `ASDDataset` for structured ASD/TD data
  - Data augmentations for robust generalization
  - Train / validation / test data loaders
  - Checkpointing of best model based on validation accuracy
  - Training history plots and confusion matrix

- **Web Application (`app.py` / `flask_app.py`)**
  - Modern single-page style UI (HTML/CSS/JS) with:
    - Image upload
    - Preview of the selected image
    - Result visualization with prediction, confidence, and probabilities
  - Flask backend exposing:
    - `/` – main UI
    - `/predict` – JSON API for inference
    - `/health` – health check (device + model status)

- **Command-Line Interface (`asd_cli.py`)**
  - Simple CLI for image analysis:
    - `python asd_cli.py <image_path>`
  - Rich console output:
    - Prediction + formatted confidence
    - ASD/TD probability breakdown
    - Inference time
    - Interpretation + disclaimer

- **Model Evaluation & Analysis**
  - `test_model_analysis.py` – full test set evaluation:
    - Accuracy, AUC, per-class precision/recall/F1
    - ROC + PR curves
    - Confidence vs accuracy analysis
    - Failure case analysis and reporting
  - `analyze_results.py` – checkpoint introspection
  - `final_model_summary.py` – final, human-readable model report:
    - Strengths, weaknesses, risks, and deployment recommendations

- **Data Management**
  - `organize_splits.py` – converts raw data into train/val/test splits
  - Balanced ASD/TD structure with reproducible splits

---

## 🧩 Project Structure

```text
.
├── app.py                     # Lightweight Flask web app with inline HTML UI
├── flask_app.py               # Full Flask API + template-based web interface
├── asd_cli.py                 # Command-line interface for ASD prediction
├── pytorch_train.py           # End-to-end EfficientNet-B4 training pipeline
├── test_model_analysis.py     # Comprehensive test and failure analysis
├── analyze_results.py         # Checkpoint inspection & stats
├── final_model_summary.py     # Final report & deployment recommendations
├── organize_splits.py         # Train/val/test split creation script
├── requirements.txt           # Project dependencies
├── config/                    # (Optional) config/data-related files
├── data/                      # Raw and processed datasets (ASD / TD)
│   ├── raw/
│   └── processed/
├── pytorch_results/           # Trained model checkpoints & plots
├── test_analysis/             # Evaluation outputs & JSON reports
├── logs/                      # Training / analysis logs
└── models/                    # (Optional) additional models / artifacts
```

---

## 🧠 Model Architecture

- **Base model**: `efficientnet_b4` (from `timm`)
- **Classifier head**:
  - Dropout(0.3) → Linear → ReLU → Dropout(0.2) → Linear(2 classes)
- **Input**: RGB images resized to `224 × 224`
- **Normalization**: ImageNet statistics  
  (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)

The same architecture is reused consistently across:

- Training (`pytorch_train.py`)
- Web API (`app.py`, `flask_app.py`)
- CLI (`asd_cli.py`)
- Test analysis (`test_model_analysis.py`)

---

## 📦 Installation

1. **Clone the repository**

```bash
git clone <YOUR_REPO_URL>.git
cd <YOUR_REPO_NAME>
```

2. **Create and activate a virtual environment** (recommended)

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate
```

3. **Install dependencies**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> Note: PyTorch installation may depend on your CUDA version. For GPUs, you may want to install PyTorch from the official website with the appropriate CUDA wheels.

---

## ▶️ Running the Application

### 1. Web App (single-file UI – `app.py`)

This version bundles the frontend HTML/CSS/JS directly in the Python script.

```bash
python app.py
```

- The server will start at: `http://localhost:5000`
- Upload a face image (JPG/PNG) and view:
  - Prediction: `ASD` or `TD`
  - Confidence score
  - ASD vs TD probability
- Includes a `/health` endpoint for basic status checks.

### 2. Web App with Templates (`flask_app.py`)

This version uses Flask templates (`templates/`) for a more traditional setup.

```bash
python flask_app.py
```

Endpoints:

- `GET /` – home page
- `GET /upload` – image upload UI
- `POST /predict` – JSON prediction API
- `GET /health` – health check

On first run, if templates do not exist, `flask_app.py` will auto-generate:

- `templates/base.html`
- `templates/index.html`
- `templates/upload.html`
- `templates/result.html`

### 3. Command-Line Interface (`asd_cli.py`)

```bash
python asd_cli.py path/to/image.jpg
```

Example output:

- Prediction (`ASD` / `TD`)
- Confidence category (Very High/High/Medium/Low)
- ASD/TD percentage probabilities
- Inference time
- Interpretation + safety disclaimer

---

## 🏋️ Training the Model

The training pipeline expects data organized as:

```text
data/
  raw/
    ASD/
      *.jpg / *.png ...
    TD/
      *.jpg / *.png ...
  processed/
    train/
      ASD/, TD/
    validation/
      ASD/, TD/
    test/
      ASD/, TD/
```

### 1. Organize Data Splits

From consolidated raw data to train/val/test:

```bash
python organize_splits.py
```

This will create reproducible splits under `data/processed/`.

### 2. Start Training

```bash
python pytorch_train.py
```

During training:

- Uses GPU if available
- Logs epoch-wise train/validation loss and accuracy
- Saves the **best model checkpoint** to:
  - `pytorch_results/pytorch_efficientnet_asd_best_model.pth` (by default)
- Generates:
  - Training curves (`*_training_history.png`)
  - Confusion matrix (`*_confusion_matrix.png`)
  - Text report (`*_results.txt`)

---

## 📈 Evaluation & Analysis

### 1. Checkpoint Analysis

```bash
python analyze_results.py
```

Outputs:

- Best validation accuracy
- Training vs validation accuracy
- Architecture summary and device info

### 2. Comprehensive Test Analysis

```bash
python test_model_analysis.py
```

This will:

- Run the model on the full test set
- Compute:
  - Overall accuracy
  - AUC score
  - Per-class precision, recall, F1
- Analyze failure cases:
  - Misclassification patterns (`ASD → TD`, `TD → ASD`)
  - Confidence distribution for correct vs incorrect predictions
  - Performance at different confidence thresholds
- Generate:
  - `test_analysis/comprehensive_analysis.png`
  - `test_analysis/detailed_analysis_report.json`

### 3. Final Model Summary

```bash
python final_model_summary.py
```

Provides a **narrative report** summarizing:

- Global performance (accuracy, AUC, failures)
- Per-class metrics
- Failure modes and bias considerations
- Deployment recommendations and confidence thresholds

---

## 🔍 Ethical & Medical Disclaimer

This project is intended for **research and educational purposes only**.

- It is **not** a medical device.
- It must **not** be used for clinical diagnosis or treatment decisions.
- Any deployment in sensitive contexts (e.g., healthcare) requires:
  - Clinical validation
  - Ethical review
  - Robust privacy and compliance measures

Every UI and CLI path includes explicit disclaimers to emphasize this.

---

## 💼 Resume Highlights

This project demonstrates:

- **Deep Learning Expertise**
  - Transfer learning with EfficientNet-B4
  - PyTorch training loops with custom datasets and augmentations
  - GPU-aware design and optimization

- **End-to-End ML Engineering**
  - Data preprocessing and split management
  - Training, validation, testing, and analysis
  - Model checkpointing and performance tracking

- **Production-Oriented Deployment**
  - Flask API with both JSON and HTML frontends
  - Health check endpoint for monitoring
  - Consistent model loading and inference pipeline

- **Software Engineering Practices**
  - Clear project structure and modular scripts
  - Separation of concerns (training vs inference vs analysis)
  - Automated report generation and visualization

You can highlight this project on your resume under, for example:

> **Deep Learning / Computer Vision Project – ASD Detection System**  
> - Built a full PyTorch + Flask pipeline for ASD detection from facial images using EfficientNet-B4  
> - Implemented GPU-optimized training, evaluation, and deployment with web UI and CLI tools  
> - Performed comprehensive model analysis, including ROC/PR curves, failure case mining, and production-ready reporting

---

## 🔧 Future Work

Potential enhancements:

- Integrate experiment tracking tools (e.g., Weights & Biases)
- Add configuration management (YAML/CLI configs for hyperparameters)
- Implement Grad-CAM / saliency maps for model explainability
- Containerize the app with Docker for simplified deployment
- Add authentication and rate limiting for a production API
