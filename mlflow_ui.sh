#!/usr/bin/env bash
# Launch the MLflow UI.
# macOS: port 5000 is reserved by AirPlay Receiver — we use 5001.
# Colab:  swap the two lines below (use the ngrok block instead).

set -e
TRACKING_URI="$(python3 -c 'from config import cfg; print(cfg.training.mlflow_tracking_uri)')"
PORT="$(python3 -c 'from config import cfg; print(cfg.training.mlflow_ui_port)')"

echo "Starting MLflow UI  →  http://127.0.0.1:${PORT}"
mlflow ui --backend-store-uri "file://${TRACKING_URI}" \
          --host 127.0.0.1 \
          --port "${PORT}"

# ── Colab alternative (uncomment and run instead) ──────────────────────────
# pip install pyngrok -q
# from pyngrok import ngrok
# import subprocess, mlflow
# mlflow.set_tracking_uri(cfg.training.mlflow_tracking_uri)
# subprocess.Popen(["mlflow", "ui", "--port", "5001"])
# public_url = ngrok.connect(5001)
# print("MLflow UI →", public_url)
