# Credit Card Fraud Detection with PySpark

Fraud detection on the Kaggle IEEE-CIS transaction data with a PySpark Gradient Boosted Trees model, served through FastAPI with a React front end and Prometheus/Grafana monitoring.

## Result

On the validation split in `notebooks/fraud_detection_pipeline.ipynb`, Gradient Boosted Trees gave the best F1 of the three models tried:

| Model | F1 |
|---|---|
| Gradient Boosted Trees | **0.97** (0.9695) |
| Logistic Regression | 0.9649 |
| Random Forest | 0.9636 |

## How it fits together

- `notebooks/fraud_detection_pipeline.ipynb`: preprocessing, training, evaluation. Saves `models/preprocessing_pipeline` and `models/gbt_fraud_model`.
- `app/main.py`: FastAPI service with `POST /predict_single`, `POST /predict_batch` and a Prometheus `/metrics` endpoint.
- `frontend/`: React UI for single and batch predictions.
- `docker-compose.yml`: API (port 8000), front end (3000), Prometheus (9090), Grafana (3001).
- `tests/`: pytest tests for both prediction endpoints.

## How to run

1. Download the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) CSVs into `data/raw/` (they are not in git).
2. Run `notebooks/fraud_detection_pipeline.ipynb` to train the models and write them to `models/`.
3. Start everything:

```bash
docker compose up --build
```

The UI is at http://localhost:3000, API docs at http://localhost:8000/docs, and Grafana at http://localhost:3001.

To run the API without Docker (needs Java and Spark 3.3):

```bash
conda env create -f environment.yml && conda activate cc_fraud
uvicorn app.main:app --port 8000
```
