# Diabetes Risk Predictor

## Overview

This project investigates the use of supervised machine learning for early-stage diabetes risk classification using demographic information and reported symptoms.

Two classification algorithms are evaluated:

- Logistic Regression
- Random Forest

The best-performing model on the test dataset is automatically selected and saved for subsequent predictions.

## Dataset

The project uses the **Early Stage Diabetes Risk Prediction Dataset** from the UCI Machine Learning Repository.

The dataset contains 520 observations and 16 predictive features collected through patient questionnaires at Sylhet Diabetes Hospital in Bangladesh.

Source: UCI Machine Learning Repository  
DOI: 10.24432/C5VG8H

The dataset is distributed under the CC BY 4.0 licence.

## Machine Learning Pipeline

1. Data loading
2. Data preprocessing
3. Categorical feature encoding
4. Stratified train/test split
5. Logistic Regression training
6. Random Forest training
7. Model evaluation
8. Model comparison
9. Best-model selection
10. Prediction on new observations

## Technologies

- Python
- Pandas
- Scikit-learn
- Joblib

## Evaluation

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score

## Usage

Install dependencies:

```bash
pip install -r requirements.txt