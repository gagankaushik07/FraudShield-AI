<p align="center">
  <img src="https://img.shields.io/badge/Project-FraudShield%20AI-26327a?style=for-the-badge" alt="FraudShield AI" />
  <img src="https://img.shields.io/badge/Focus-Financial%20Fraud%20Detection-167c80?style=for-the-badge" alt="Financial Fraud Detection" />
  <img src="https://img.shields.io/badge/Research-PaySim%20%7C%20Graph%20ML-7654a8?style=for-the-badge" alt="PaySim and Graph ML research" />
</p>

<h1 align="center">FraudShield AI</h1>

<p align="center">
  <strong>AI-Powered Financial Fraud Detection, Graph Intelligence & Explainable Machine Learning</strong>
  <br />
  A research-oriented platform for exploring transaction risk, account relationships and model behaviour.
</p>

<p align="center">
  <a href="https://fraudshield-ai-dq52.onrender.com/"><strong>Live Demo</strong></a>
  &nbsp;·&nbsp;
  <a href="https://fraudshield-ai-dq52.onrender.com/docs"><strong>API Documentation</strong></a>
  &nbsp;·&nbsp;
  <a href="https://fraudshield-ai-dq52.onrender.com/api/health"><strong>API Health</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/gagankaushik07/FraudShield-AI"><strong>Source Code</strong></a>
</p>

<p align="center">
  <a href="https://github.com/gagankaushik07/FraudShield-AI/actions/workflows/frontend-validation.yml">
    <img src="https://github.com/gagankaushik07/FraudShield-AI/actions/workflows/frontend-validation.yml/badge.svg?branch=feat/premium-frontend-redesign" alt="Frontend validation workflow" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black" alt="React 19" />
  <img src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white" alt="Docker" />
</p>

---

## Overview

**FraudShield AI** is an academic AI and Data Science research project that brings together:

- **Transaction-level fraud-risk modelling** with XGBoost.
- **Graph machine learning research** with GraphSAGE-based transaction-network analysis.
- **Explainable AI** using global and local TreeSHAP feature contributions.
- **Model evaluation and governance**, including calibration, a validation-selected operating threshold and held-out test reporting.
- **Global financial intelligence** through public-source country statistics and financial-sector reporting.
- **An interactive web application** for exploring model outputs, transaction records, graph relationships and intelligence sources.

The platform is designed for research, experimentation, technical demonstration and education. It is not connected to a bank, card network, payment processor or live customer account.

> [!IMPORTANT]
> **Research-use notice:** The transaction detection research uses synthetic PaySim data and retrospective model outputs. Model scores are not confirmed fraud findings. Global intelligence layers contain public-source statistics and reporting, not live transaction feeds. FraudShield AI is not a production fraud-prevention service and must not be used as the sole basis for blocking accounts, accusing individuals or making financial decisions.

## Explore the live platform

| Workspace | What it provides |
|---|---|
| **Risk Intelligence** | Held-out evaluation metrics, calibration information, class composition and the frozen operating policy. |
| **Transaction Explorer** | Filtering and inspection of risk-ranked test prediction records. |
| **Investigation Studio** | A bounded review queue for model-flagged records. Review notes and statuses are temporary browser-side state. |
| **Explainable AI** | Global and local TreeSHAP explanations for the selected XGBoost model. |
| **Network Graph** | A bounded validation transaction graph with pseudonymized entities and stored XGBoost / GraphSAGE scores. |
| **Model Governance** | Model configuration, calibration, threshold policy, evaluation integrity and limitations. |
| **Global Intelligence & Infrastructure** | An interactive globe with country profiles, public-source intelligence layers, deployment health and browser-measured API response time. |

The guest profile is informational. The current demo does not provide user authentication, personal bank-account connections or persistent case management.

## Research methodology

### Dataset: PaySim

The primary transaction research dataset is **PaySim**, a synthetic mobile-money transaction simulator. The project uses chronological training, validation and test partitions to reduce temporal leakage and evaluates model behaviour on later simulation periods.

| Research data item | Current project value |
|---|---:|
| Processed transaction population | 6,362,620 |
| Fraud cases in the processed population | 8,213 |
| Held-out test prediction rows | 955,744 |
| Fraud cases in the held-out test report | 4,010 |
| Validation graph edges exposed by the graph explorer | 943,289 |

The full raw and processed research datasets are not included in the public deployment bundle. Selected model, calibration, explanation and prediction artefacts are packaged for the demo. Individual ground-truth labels are not exposed in public transaction and graph responses. Public graph identifiers are pseudonymized.

### XGBoost transaction-risk model

The selected tabular model is **XGBoost with eta = 0.05**. The deployed prediction workflow uses Platt probability calibration. Its operating threshold was selected using validation data from simulation steps 351–377 and frozen before final held-out test evaluation.

**Reported held-out test results**

| Metric | Result |
|---|---:|
| Test transactions | 955,744 |
| Fraud cases | 4,010 |
| Fraud prevalence | 0.4196% |
| PR-AUC | 0.34047 |
| ROC-AUC | 0.97659 |
| Precision at frozen threshold | 44.91% |
| Recall at frozen threshold | 42.62% |
| F1 at frozen threshold | 0.43736 |
| Frozen operating threshold | 0.393731 |

These figures describe the project's synthetic held-out experiment only. They are not a claim of performance on real financial institution data. Results can change under distribution shift, and evaluation metrics must be interpreted in the context of class imbalance and the selected operating threshold.

### Graph machine learning: GraphSAGE

FraudShield AI represents transaction relationships as a graph:

- Nodes represent pseudonymized account-like entities.
- Edges represent transaction relationships.
- Graph exploration is bounded to the validation subgraph returned by the application.
- The graph workspace supports risk-ranked edge exploration, simulation-step filters and node/edge inspection.

The graph view can display XGBoost calibrated validation probabilities and stored Temporal GraphSAGE validation predictions. **GraphSAGE values in the public explorer are stored predictions, not live GraphSAGE inference.** They should not be assumed to be calibrated probabilities or directly compared with calibrated XGBoost probabilities.

A connection or flagged edge is not proof of fraud. The graph explorer does not expose individual ground-truth fraud labels.

### Explainable AI: TreeSHAP

The explainability workspace presents global and local TreeSHAP feature contributions for the selected XGBoost model.

- Global explanations summarise feature contributions across a set of predictions.
- Local explanations help inspect feature contributions for selected examples.
- SHAP values describe model behaviour under the chosen model and data setup.

SHAP attribution is not causal evidence. A feature contribution does not prove why a transaction occurred or establish fraudulent intent.

### Global financial intelligence

The Global Intelligence workspace displays public-source information in distinct layers. These sources retain their own definitions, geographic coverage and reporting periods; they are **not combined into a single fraud score**.

| Source | What the platform displays | Interpretation |
|---|---|---|
| **UNODC** | Recorded fraud and cyber-related fraud statistics, country counts, rates per 100,000 population and historical series where available. | Recorded offences reported by national authorities are not a complete count of all fraud events and are not real-time transactions. Missing or suppressed observations are not treated as zero. |
| **FBI IC3 (2025 report)** | Published top foreign complainant countries and reported international wire destinations included in the report. | A complainant's country does not necessarily identify where the crime occurred. Destination tables are limited to the countries reported. |
| **ECB PAY** | Available half-yearly payment-fraud series for the value of fraudulent credit transfers sent by the payer's PSP, in EUR millions. | This is a payment-system value measure, not an offence count or a per-capita fraud rate. |
| **INTERPOL** | Global financial-fraud threat-assessment context. | Qualitative global threat context, not a standardized country-level incident dataset. |

The same workspace shows the actual Render hosting region, API health, required model-asset status and browser-measured API response time. Singapore refers to the Render hosting region, not the location of a fraud event.

Public country-level intelligence data is separate from the synthetic PaySim transaction-model dataset. It does not contain the 21 model-ready transaction features required by the scoring endpoint and is not substituted into the transaction-level model workflow.

## Technology stack

| Layer | Technologies |
|---|---|
| Frontend | React, Vite, Tailwind CSS, Framer Motion, Lucide React |
| Charts and visualisation | Apache ECharts, Cytoscape.js, globe.gl |
| Backend API | Python, FastAPI, Uvicorn, Pydantic |
| Data and storage | DuckDB, Parquet-based research and prediction artefacts |
| Machine learning | XGBoost, scikit-learn, NumPy, SciPy, TreeSHAP |
| Graph research | GraphSAGE, temporal transaction-network modelling |
| Deployment | Docker multi-stage build, Render |
| CI | GitHub Actions: backend compilation, frontend build, lint and Docker image build |

## Architecture

The production application is delivered as a single Docker web service:

    FraudShield-AI/
    ├── backend/
    │   └── api/
    │       ├── main.py
    │       ├── public_intelligence.py
    │       └── ecb_intelligence.py
    ├── frontend/
    │   ├── src/
    │   │   ├── App.jsx
    │   │   └── GlobalFraudIntelligencePage.jsx
    │   └── public/
    │       ├── data/
    │       ├── financial-fraud-detection/
    │       ├── graph-fraud-detection/
    │       ├── explainable-fraud-detection/
    │       └── paysim-research-methodology/
    ├── deployment/
    │   ├── assets/
    │   └── assets-manifest.json
    ├── Dockerfile
    ├── render.yaml
    └── README.md

**Request flow**

    Browser
       |
       v
    React + Vite frontend
       |
       | same-origin HTTP requests
       v
    FastAPI application
       |
       +--> Model and calibration assets
       +--> Prediction / evaluation artefacts
       +--> Graph and explainability artefacts
       +--> Public intelligence data services

The Dockerfile builds the React frontend in a Node.js stage and copies the resulting static assets into the Python runtime image. FastAPI serves the frontend and API from the same public web service.

## Run locally

### Prerequisites

- Python 3.12
- Node.js 22 or compatible current LTS release
- npm
- Git

Docker is optional for local development. The production deployment uses the repository's Dockerfile.

### 1. Clone the repository

    git clone https://github.com/gagankaushik07/FraudShield-AI.git
    cd FraudShield-AI

The deployment bundle includes selected model and demo assets under **deployment/assets/**. The full raw and processed research datasets are not included.

### 2. Create the Python environment

Linux / WSL:

    python3.12 -m venv .venv-render
    source .venv-render/bin/activate
    python -m pip install --upgrade pip
    pip install -r backend/requirements-render.lock

### 3. Configure and start the backend

    export FRAUDSHIELD_ENV=development
    export FRAUDSHIELD_GRAPH_ID_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
    export FRAUDSHIELD_DUCKDB_MEMORY_LIMIT=128MB
    export FRAUDSHIELD_DUCKDB_THREADS=1

    uvicorn backend.api.main:app --host 0.0.0.0 --port 8000

Backend endpoints:

- Health: http://localhost:8000/api/health
- Interactive API documentation: http://localhost:8000/docs

### 4. Install and start the frontend

Open a second terminal:

    cd FraudShield-AI/frontend
    npm ci
    npm run dev -- --host 0.0.0.0

Open http://localhost:5173 in your browser. The Vite development server proxies **/api** requests to the FastAPI service on port 8000.

### 5. Build and lint

    cd frontend
    npm run build
    npm run lint

The frontend lint command may report existing warnings; review the output and distinguish warnings from errors.

## API reference

The complete interactive schema is available at the live [Swagger UI](https://fraudshield-ai-dq52.onrender.com/docs).

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/health | Backend and required-asset health |
| GET | /api/v1/overview | Held-out evaluation overview |
| GET | /api/v1/model | Selected model metadata and policy |
| GET | /api/v1/metrics | Aggregate evaluation metrics |
| GET | /api/v1/transactions | Bounded, filterable test prediction records |
| GET | /api/v1/transactions/{test_row_index} | One test prediction record |
| POST | /api/v1/score | Score a supplied model-ready feature vector |
| GET | /api/v1/explainability/global | Global TreeSHAP summary |
| GET | /api/v1/explainability/local | Bounded local TreeSHAP examples |
| GET | /api/v1/graph/summary | Graph asset and model summary |
| GET | /api/v1/graph/network | Bounded, risk-ranked graph response |
| GET | /api/v1/intelligence/coverage | Public intelligence country/year coverage |
| GET | /api/v1/intelligence/countries | Country-level intelligence data |
| GET | /api/v1/intelligence/countries/{iso3} | Country profile and historical indicators |
| GET | /api/v1/intelligence/ecb/payment-fraud | ECB payment-fraud series |

The scoring endpoint expects the complete set of **21 numeric, model-ready features plus a transaction type**. It does not derive account history or temporal features from raw banking events. Use the API documentation for the request schema and validation rules.

## SEO and public research pages

The current development build includes static, independently addressable research pages:

- Financial fraud detection: /financial-fraud-detection/
- GraphSAGE fraud detection: /graph-fraud-detection/
- Explainable AI: /explainable-fraud-detection/
- PaySim methodology: /paysim-research-methodology/

The pages are served as static HTML and have individual titles, descriptions, canonical URLs, WebPage structured data and crawlable links between related topics. They are included in the published sitemap:

- [AI Financial Fraud Detection](https://fraudshield-ai-dq52.onrender.com/financial-fraud-detection/)
- [GraphSAGE Fraud Detection](https://fraudshield-ai-dq52.onrender.com/graph-fraud-detection/)
- [Explainable AI for Fraud Detection](https://fraudshield-ai-dq52.onrender.com/explainable-fraud-detection/)
- [PaySim Research Methodology](https://fraudshield-ai-dq52.onrender.com/paysim-research-methodology/)

The website's crawler files are:

- Robots rules: https://fraudshield-ai-dq52.onrender.com/robots.txt
- XML sitemap: https://fraudshield-ai-dq52.onrender.com/sitemap.xml

## Deployment

The repository includes a Render Blueprint and a multi-stage Dockerfile.

Current Render configuration:

- Service type: Docker web service
- Plan: Free
- Region: Singapore
- Health check: /api/health
- Automatic deployment: disabled
- Graph identifier secret: generated by Render
- DuckDB memory limit: 128 MB
- DuckDB threads: 1

To build the image locally:

    docker build -t fraudshield-ai .

To deploy a release, use the Render dashboard and deploy the approved Git commit. Automatic deployment is disabled in the Blueprint, so a Git push alone does not publish a new version.

The Render free service may spin down after inactivity, so the first request after a period without traffic can be delayed. The application assets are included in the Docker image; do not rely on the container filesystem for persistent user-generated data.

## Responsible use and limitations

- This is a research and educational demonstration, not a production banking or payment security product.
- The core transaction model uses synthetic PaySim data, not live customer transactions.
- Public-source country statistics are separate from the synthetic transaction model.
- Model scores are estimates and must not be described as confirmed fraud.
- Graph relationships and model flags do not establish a person's intent or wrongdoing.
- GraphSAGE outputs in the public graph explorer are stored validation predictions, not live inference.
- Graph model scores are not necessarily calibrated probabilities.
- SHAP contributions describe model behaviour; they do not prove causation.
- Public transaction and graph responses withhold individual ground-truth labels.
- Graph node and edge identifiers are pseudonymized for the public demo.
- Investigation notes and statuses are temporary browser-side state, not persistent case records.
- The current demo has no user login, personal account dashboard or live bank/payment-provider connection.
- Do not enter passwords, PINs, OTPs, card numbers, bank credentials or other sensitive financial information.
- Do not use this research demo alone to block accounts, accuse people or make financial decisions.

For an actual cyber-financial fraud incident in India, contact the bank through its official channel and use the Government of India's [National Cyber Crime Reporting Portal](https://cybercrime.gov.in/). The portal lists **1930** for reporting financial cyber fraud.

## Contributing and research use

This repository is an evolving academic and engineering project. Contributions should preserve reproducibility, avoid data leakage between temporal partitions, document dataset provenance and keep model limitations explicit.

Before submitting a change:

1. Explain the research or engineering motivation.
2. Identify data, model, API or frontend components affected.
3. Keep secrets and sensitive data out of commits.
4. Run the relevant tests, frontend build and lint checks.
5. Document changes to evaluation methodology and public API behaviour.

## Project links

- **Live application:** https://fraudshield-ai-dq52.onrender.com/
- **GitHub repository:** https://github.com/gagankaushik07/FraudShield-AI
- **API documentation:** https://fraudshield-ai-dq52.onrender.com/docs
- **API health:** https://fraudshield-ai-dq52.onrender.com/api/health
- **Google sitemap:** https://fraudshield-ai-dq52.onrender.com/sitemap.xml

---

<p align="center">
  <strong>FraudShield AI</strong>
  <br />
  Detect · Investigate · Explain
  <br />
  <sub>Academic AI and Data Science research project.</sub>
</p>
