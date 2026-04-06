# Credit Card Fraud Detection

A machine learning pipeline to detect fraudulent credit card transactions on a highly imbalanced dataset, packaged as a Dockerized REST API.

## Overview

Credit card fraud datasets are heavily skewed — fraudulent transactions make up less than 0.2% of all records. This project tackles that challenge using under-sampling techniques to balance the classes, trains a Logistic Regression classifier, and serves predictions via a containerized API.

## Tech Stack

- **ML**: scikit-learn, pandas, NumPy
- **Deployment**: Docker, docker-compose
- **API**: Python (Flask/FastAPI)

## Project Structure

```
credit-card-fraud-detection/
├── Project_10_Credit_Card_Fraud_Detection.ipynb  # EDA + model training
├── mainX.py          # Model training script
├── app_n.py          # API server
├── var.py            # Config/variables
├── cfd.pkl           # Trained model (serialized)
├── Dockerfile
├── docker-compose.yaml
└── requirements.txt
```

## Getting Started

### Run locally

```bash
pip install -r requirements.txt
python app_n.py
```

### Run with Docker

```bash
docker-compose up --build
```

## Key Concepts

- **Class imbalance**: Dataset has ~284k legitimate vs ~492 fraudulent transactions
- **Under-sampling**: Balanced the training set by sampling equal numbers from each class
- **Evaluation**: Focused on recall over accuracy — catching fraud matters more than overall correctness

## Results

Logistic Regression on balanced data achieved strong recall on the minority (fraud) class. See the notebook for full metrics and visualizations.
