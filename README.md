# GNR Topological Indices & Machine Learning Pipeline

This repository provides a reproducible workflow for:
- Computing and analyzing neighborhood degree–sum based topological indices of graphene nanoribbons (GNRs).
- Training a logistic regression classifier to evaluate predictive performance.

## Contents
- `gnr_ml_pipeline.py`: Main script containing descriptor labels, ML pipeline, and visualization code.
- `requirements.txt`: List of required Python packages.
- `README.md`: This documentation.

## Installation
Clone this repository and install dependencies:
```bash
git clone https://github.com/YOUR_USERNAME/GNR-Topological-Indices-ML.git
cd GNR-Topological-Indices-ML
pip install -r requirements.txt
```

## Usage
Run the main script:
```bash
python gnr_ml_pipeline.py
```

Outputs:
- Confusion matrix plot (`confusion_matrix.png`)
- ROC curve plot (`roc_curve.png`)
- Logistic regression coefficient plot with descriptor names (`logistic_regression_coefficients.png`)


