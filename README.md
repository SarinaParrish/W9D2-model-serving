# W9D2 Mini Project — Model Serving with FastAPI

This project demonstrates a minimal model serving system that supports:

- Online inference via a REST API (FastAPI)
- Batch inference using a CSV processing script
- Basic monitoring with Prometheus metrics
- Containerized deployment using Docker

The goal of this assignment is to show an end-to-end workflow for serving a trained machine learning model in both real-time and batch modes.

---

## Project Structure

.
├── app/
│ ├── init.py
│ ├── main.py # FastAPI application
│ └── metrics.py # Prometheus instrumentation
├── data/
│ ├── input.csv # Sample batch input
│ └── predictions.csv # Batch inference output
├── models/
│ ├── train_model.py # Training script
│ └── baseline.joblib # Trained model
├── batch_infer.py # Batch inference script
├── Dockerfile
├── requirements.txt
├── README.md
└── screenshots/
└── metrics.png # Screenshot of /metrics endpoint

---

## Setup Instructions (Local)

### 1. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
2. Install dependencies
pip install -r requirements.txt
3. Train the baseline model
python models/train_model.py
This generates models/baseline.joblib.
Running the API Locally
Start the FastAPI server:
uvicorn app.main:app --reload
The API will be available at:
http://localhost:8000
API Usage Examples
Health Check
curl http://localhost:8000/health
Response:
{"status":"ok"}
Prediction Endpoint
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"x1":1.0,"x2":2.0}'
Response:
{
  "score": 0.73,
  "model_version": "v1.0"
}
Metrics Endpoint
curl http://localhost:8000/metrics
This endpoint exposes Prometheus metrics, including:
Request count
Request latency (Histogram)
A screenshot of this endpoint is included in screenshots/metrics.png.
Batch Inference
The batch inference script processes a CSV file and writes predictions to a new CSV file.
Usage
python batch_infer.py data/input.csv data/predictions.csv
Input Format
The input CSV must contain the following columns:
x1,x2
Output
The output CSV will contain all original columns plus:
prediction
The script also prints:
Number of rows processed
Total processing time
Docker Instructions
Build the Docker image
docker build -t model-server:v1 .
Run the Docker container
docker run -p 8000:8000 model-server:v1
Test the container
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"x1":1.0,"x2":2.0}'
curl http://localhost:8000/metrics
Notes
The model is intentionally simple (Logistic Regression with two features) to keep the focus on model serving infrastructure.
Prometheus is used only for metric exposition; no external monitoring setup is required.
Author
Sarina Parrish