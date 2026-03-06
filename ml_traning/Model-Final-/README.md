# Multimodal Fraud Detection System

## 1 Project Overview

This project implements a multimodal fraud detection system that leverages both tabular transaction data and image-based analysis to identify fraudulent activities. By combining multiple modalities, the system achieves higher accuracy and robustness compared to single-modality approaches.

### Key Components:
- **Tabular Model**: Uses XGBoost or LightGBM to analyze structured transaction data (e.g., amount, time, user features) and output fraud probabilities.
- **Vision Model**: Employs a ResNet18 CNN to process images (e.g., transaction receipts or user-uploaded photos) for visual fraud indicators.
- **Fusion Model**: Applies logistic regression stacking to combine probabilities from tabular and vision models, producing a final fraud decision with business rules (e.g., auto-block if probability > 0.95).

The system is designed for production use, incorporating hyperparameter tuning, model calibration, early stopping, and comprehensive evaluation metrics.

## 2 Project Architecture

The pipeline processes inputs through three stages:

1. **Tabular Processing**: Transaction data → Feature engineering → XGBoost/LightGBM → Fraud probability (P_tab).
2. **Vision Processing**: Images → ResNet18 CNN → Fraud probability (P_vis).
3. **Fusion**: Combine P_tab and P_vis → Logistic Regression Stacking → Final decision (fraud/non-fraud).

### Architecture Diagram
```
[Tabular Data] --> [Tabular Model] --> P_tab
[Images]       --> [Vision Model]  --> P_vis
                                      |
                                      v
[P_tab + P_vis] --> [Fusion Model] --> Final Fraud Decision
```

This modular design allows for independent training and easy scalability.

## 3 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Steps
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/multimodal-fraud-detection.git
   cd multimodal-fraud-detection
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   If using a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Prepare data: Place tabular data in `data/tabular_dataset.csv` and images in `data/images_dataset/`.

## 4 Project Folder Structure

- **src/**: Source code for the system.
  - **biai_fraud/tabular/**: Tabular model training, evaluation, and inference scripts.
  - **biai_fraud/vision/**: Vision model training, evaluation, and inference scripts.
  - **biai_fraud/fusion/**: Fusion model training, evaluation, and inference scripts.
  - **biai_fraud/config/**: Configuration files (e.g., YAML for hyperparameters).
- **artifacts/**: Trained models, predictions, and evaluation results.
  - **models/**: Saved model files (e.g., xgb_model.pkl, best_model.pth).
  - **predictions/**: Numpy arrays of predictions.
  - **results/**: JSON files with metrics.
- **data/**: Datasets (not included in repo; add your own).
  - **tabular_dataset.csv**: Transaction data.
  - **images_dataset/**: Directory of images.
  - **images_labels.csv**: Labels for images.
- **tests/**: Unit tests for components.
- **requirements.txt**: Python dependencies.
- **README.md**: This file.

## 5 Running the Tabular Model

To train the tabular model:

1. Ensure data is in `data/tabular_dataset.csv`.
2. Run the training script:
   ```bash
   python src/biai_fraud/tabular/train_tabular_modern.py
   ```
   - This performs hyperparameter optimization, cross-validation, and saves the model to `artifacts/models/xgb_model.pkl`.

To evaluate:
```bash
python src/biai_fraud/tabular/eval_retrained_tabular.py
```
- Outputs metrics like ROC-AUC (~0.828), expected cost, and saves to `artifacts/tabular_eval_results.json`.

## 6 Running the Vision Model

To train the vision model:

1. Ensure images and labels are in `data/images_dataset/` and `data/images_labels.csv`.
2. Run the training script:
   ```bash
   python src/biai_fraud/vision/train_cnn.py
   ```
   - Trains ResNet18 in stages (feature extraction, fine-tuning) and saves to `artifacts/best_model.pth`.

To evaluate:
```bash
python src/biai_fraud/vision/evaluate_vision.py
```
- Computes ROC-AUC (~0.988), PR-AUC, and saves to `artifacts/vision_eval_results.json`.

## 7 Running the Fusion Model

To train the fusion model:

1. Ensure tabular and vision models are trained and predictions available.
2. Run the training script:
   ```bash
   python src/biai_fraud/fusion/train_fusion.py
   ```
   - Trains logistic regression on combined probabilities and saves to `artifacts/fusion_model.pkl`.

To evaluate:
```bash
python src/biai_fraud/fusion/evaluate_fusion.py
```
- Outputs ensemble metrics, cost, and fairness checks; saves to `artifacts/fusion_eval_results.json`.

## 8 Quick Demo

Run a demo of critical improvements:
```bash
python src/demo_critical_improvements.py
```
- Demonstrates threshold stability, ensemble strategies, etc.

## 9 Production Deployment

- Use inference engines: `InferenceEngine` for tabular, `VisionInferenceEngine` for vision, `predict_final` for fusion.
- For deployment, consider Docker or cloud services.

## Contributing

Fork the repo, make changes, and submit a PR. Run tests: `pytest tests/ -v`.

## License

MIT License.
