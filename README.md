# AI-Enhanced ICU Ventilation Assistant — Research Prototype

An educational machine-learning prototype that demonstrates regression modelling for tidal-volume estimation from synthetic patient-related parameters.

> **Critical safety notice:** This repository is not a medical device, clinical decision-support system, ventilator controller, or treatment recommendation. Do not use it with patients or connect it to clinical equipment. The synthetic data and model are for software/ML learning only. Real clinical development requires qualified clinicians, ethically approved representative data, rigorous external validation, regulatory review and safety engineering.

## Features
- Reproducible synthetic dataset generator.
- Random Forest regression pipeline.
- Train/test evaluation with MAE, RMSE and R².
- FastAPI endpoint for demonstration predictions.
- Explicit input bounds and safety disclaimer.

## Setup
```bash
pip install -r requirements.txt
python src/train_model.py
uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

The reported metrics are calculated from the generated synthetic dataset and must not be represented as the performance of your original academic project.
