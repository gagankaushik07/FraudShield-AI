# FraudShield AI

### Global Financial Fraud Intelligence & Protection Platform

FraudShield AI is an AI-driven research and engineering project for
financial transaction fraud detection, graph intelligence,
explainable machine learning, and fraud victim assistance.

The objective is to investigate how machine learning and graph-based
approaches can support financial fraud analysis and help make
investigation workflows more understandable.

> Project status: Research prototype under active development.
> The current system uses synthetic PaySim data. Independent
> evaluation on additional datasets is still in progress.
> It is not a production banking service.

---

## 1. Project Objectives

- Detect potentially fraudulent financial transactions.
- Investigate relationships between transaction accounts.
- Explore tabular machine learning and temporal graph learning.
- Explain model predictions using explainable AI.
- Evaluate model calibration and performance under distribution shift.
- Develop accessible fraud-awareness and victim-assistance workflows.
- Build an integrated web-based fraud intelligence application.

## 2. Technology Stack

### Machine Learning and Data Engineering

- Python
- NumPy and Pandas
- DuckDB
- PyArrow and Parquet
- Scikit-learn
- XGBoost
- PyTorch
- PyTorch Geometric
- Native XGBoost TreeSHAP

### Backend

- FastAPI
- Uvicorn
- DuckDB
- Pydantic

### Frontend

- React
- Vite
- Tailwind CSS
- Framer Motion
- Apache ECharts
- Cytoscape.js
- Lucide React

### Development Environment

- Ubuntu 24.04 on WSL2
- Python 3.12
- Node.js LTS
- Git and GitHub
- VS Code

## 3. Project Architecture

    FraudShield-AI/
    |
    |-- backend/
    |   |-- api/
    |       |-- main.py
    |
    |-- configs/
    |
    |-- dataset/
    |   |-- raw/
    |   |-- processed/
    |   |-- external/
    |
    |-- frontend/
    |   |-- src/
    |       |-- App.jsx
    |       |-- App.css
    |       |-- index.css
    |
    |-- artifacts/
    |
    |-- research/
    |   |-- literature/
    |   |-- experiments/
    |   |-- proposal/
    |
    |-- scripts/
    |
    |-- src/
    |
    |-- logs/
    |
    |-- requirements.txt
    |-- README.md

## 4. Current Research Dataset

Primary dataset: PaySim synthetic mobile-money transactions.

Original dataset:
- Transactions: 6,362,620
- Fraud cases: 8,213
- Account identifiers: mapped to internal graph node IDs.

The dataset is used for chronological model evaluation and
temporal transaction graph research.

Secondary dataset validation is planned using IEEE-CIS Fraud
Detection. Elliptic++ is a planned graph research extension.

## 5. Model Development

### Tabular Models

- Logistic Regression
- Random Forest
- XGBoost

### Graph Model

- Temporal GraphSAGE

### Explainability

- Native XGBoost TreeSHAP
- Global feature importance
- Local transaction explanations

### Calibration

- Platt scaling
- Frozen validation-derived operating threshold

## 6. Current Final Test Results

Selected model: XGBoost eta 0.05.

Dataset: PaySim chronological held-out test split.

| Metric | Result |
|---|---:|
| Test transactions | 955,744 |
| Fraud cases | 4,010 |
| Fraud prevalence | 0.4196% |
| PR-AUC | 0.34047 |
| ROC-AUC | 0.97659 |
| Precision | 44.91% |
| Recall | 42.62% |
| F1-score | 0.43736 |
| Frozen threshold | 0.393731 |

The test threshold was selected using validation data and frozen
before final test evaluation.

The test fraud prevalence differs substantially from validation.
Calibration and decision performance may change under distribution
shift. These results must not be interpreted as guaranteed real-world
fraud detection performance.

## 7. Graph Intelligence

The graph research uses sender and receiver account nodes connected
by transaction edges.

Completed research components include:
- Account node mapping
- Temporal graph edge construction
- Historical context sampling
- Temporal GraphSAGE training
- Validation evaluation
- XGBoost and GraphSAGE comparison
- Bounded Cytoscape.js graph exploration

Graph predictions are research outputs, not live banking inference.

## 8. Explainable AI

TreeSHAP explanations were calculated for 943,289 validation
transactions using 26 XGBoost features.

The implementation verifies prediction reproduction and SHAP
additivity.

SHAP values describe model behaviour and do not establish causality.

## 9. Running the Application

### Backend

Create and activate the main Python environment, install the
requirements, and make sure the required model and prediction
artifacts have been generated.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Start the API:

    uvicorn backend.api.main:app --host 0.0.0.0 --port 8000

API documentation:

    http://localhost:8000/docs

### Frontend

Use a Linux-native Node.js LTS installation.

    cd frontend
    npm install
    npm run dev -- --host 0.0.0.0

Frontend:

    http://localhost:5173

Production build:

    npm run build

## 10. Required Artifacts

The backend expects generated model and research artifacts,
including:

- XGBoost model checkpoint
- Platt calibration artifact
- Final evaluation report
- Validation and test prediction files
- Global and local SHAP outputs
- Validation graph edge stores
- GraphSAGE validation predictions

Large datasets, generated predictions and model artifacts are
intentionally excluded from the source repository.

They must be generated or obtained through the documented
research workflow before running all application features.

## 11. Research Roadmap

1. Complete repository and experiment documentation.
2. Integrate IEEE-CIS as an independent benchmark.
3. Extend graph research using Elliptic++.
4. Develop fraud victim-assistance workflows.
5. Improve graph investigation and suspicious-path exploration.
6. Improve API security and input validation.
7. Add model monitoring and deployment automation.
8. Publish the research demonstration.
9. Prepare a conference manuscript and capstone presentation.

## 12. Responsible Use

FraudShield AI is an academic research prototype.

It must not be used as the sole basis for financial decisions,
account blocking, fraud accusations, or recovery promises.

The project does not currently integrate with real financial
institutions or payment networks.

Do not submit actual banking passwords, PINs, OTPs, or other
sensitive financial credentials.

## 13. License

A project license will be added after reviewing the licensing
and redistribution conditions of the included code, datasets,
and third-party components.

---

Developed as an academic AI and Data Science research project.

**FraudShield AI — Detect. Investigate. Protect.**
