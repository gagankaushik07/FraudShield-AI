# FraudShield AI

### Financial Fraud Intelligence & Investigation Workspace

FraudShield AI is an academic AI and Data Science research project that brings together transaction-risk modelling, temporal graph intelligence, model explainability and an interactive web application.

**Live research demo:** [https://fraudshield-ai-dq52.onrender.com](https://fraudshield-ai-dq52.onrender.com)  
**API health:** [https://fraudshield-ai-dq52.onrender.com/api/health](https://fraudshield-ai-dq52.onrender.com/api/health)  
**Interactive API docs:** [https://fraudshield-ai-dq52.onrender.com/docs](https://fraudshield-ai-dq52.onrender.com/docs)

> **Research-use notice:** FraudShield AI's transaction model uses synthetic PaySim data and retrospective model outputs. Its Global Fraud Intelligence workspace separately displays published country-level statistics from public sources such as UNODC. Neither workspace is connected to banks, payment networks or live financial accounts. It is not a production fraud-prevention service and must not be used as the sole basis for blocking accounts, accusing customers or making financial decisions.

---

## What the application does

The web application provides seven workspaces:

| Workspace | Purpose |
|---|---|
| **Risk intelligence** | Held-out test metrics, calibration reliability, class composition and frozen decision policy |
| **Transaction explorer** | Filter and inspect risk-ranked test predictions |
| **Investigation studio** | Review a bounded queue of model-flagged records; notes and statuses are browser-session only |
| **Explainable AI** | Global and local XGBoost TreeSHAP explanations |
| **Network graph** | Explore a bounded validation transaction graph with XGBoost and stored GraphSAGE scores |
| **Model governance** | Understand the model pipeline, calibration, frozen threshold, test integrity and limitations |
| **Global intelligence & infrastructure** | One interactive world globe, selectable country profiles, UNODC/FBI IC3/ECB source layers, INTERPOL threat context, deployment health and browser-measured API response time |

A public **How to use** guide explains the research workflow and identifies features that are not part of the current demo. The guest profile is informational only; there is no sign-in or personal bank-account connection.

The interface distinguishes retrospective evaluation from scoring a newly supplied transaction. The scoring endpoint expects the complete set of **21 numeric, model-ready features** plus a transaction type; it does not derive account history or temporal features from raw banking events.

## Research data and model

### Dataset

The primary research dataset is **PaySim**, a synthetic mobile-money transaction simulator. The research pipeline uses chronological splits to reduce temporal leakage.

- Original processed population: 6,362,620 transactions
- Original fraud cases: 8,213
- Final held-out test predictions: 955,744 rows
- Final test fraud cases in the aggregate evaluation report: 4,010
- Validation graph exposed in the public graph explorer: 943,289 edges

Individual ground-truth labels are withheld from public transaction and graph responses. Public graph node and edge identifiers are pseudonymized. The published deployment bundle contains selected model and prediction artifacts, not the complete source dataset.

### Selected tabular model

The selected baseline is **XGBoost (eta = 0.05)** with Platt probability calibration. The operating threshold was selected on validation steps 351–377 and frozen before final test evaluation.

| Final held-out test metric | Result |
|---|---:|
| Test transactions | 955,744 |
| Aggregate fraud cases | 4,010 |
| Fraud prevalence | 0.4196% |
| PR-AUC | 0.34047 |
| ROC-AUC | 0.97659 |
| Precision at frozen threshold | 44.91% |
| Recall at frozen threshold | 42.62% |
| F1 at frozen threshold | 0.43736 |
| Frozen threshold | 0.393731 |

These are results for this synthetic held-out experiment. Test prevalence differs from validation prevalence, and performance may change under distribution shift. Metrics are not a promise of real-world detection quality.

### Graph research

The graph workspace visualizes a bounded validation transaction subgraph. It supports:
- XGBoost Platt-calibrated validation probabilities
- Stored Temporal GraphSAGE validation probabilities
- Risk-ranked edge selection and simulation-step filters
- Pseudonymized node and edge identifiers
- Node/edge inspection in Cytoscape.js

GraphSAGE values are stored validation predictions, not live model inference. The graph explorer does not display individual fraud labels.

### Explainable AI

Global and local TreeSHAP outputs describe the selected XGBoost model's behaviour. SHAP attribution is explanatory, not causal: a feature contribution does not establish why a real-world event occurred.

### Global public intelligence

The consolidated **Global intelligence & infrastructure** workspace uses one interactive 3D globe and Natural Earth 1:110m Admin-0 boundaries (177 country/territory features). Its country selector is populated from the full geographic boundary file, independently of whether a selected source has observations for that country.

**Selectable map layers:**
- **UNODC:** recorded fraud and cyber-related fraud, counts and rates per 100,000 population, historical country series and source footnotes. The read-only Other Crimes API requires no API key; responses are cached in memory for six hours. Latest-available mode can select a different reporting year per country. Missing and suppressed observations are not converted to zero.
- **FBI IC3 (2025):** the published top 20 foreign complainant countries and top 10 reported international wire destinations. Complainant country does not necessarily identify where a crime occurred; the destination table is limited to the countries shown in the report.
- **ECB PAY:** a half-yearly series for value of fraudulent credit transfers sent by the payer's PSP, in EUR millions, for available European country reference areas. It is a payment-system value measure, not an offence count or per-capita rate. The API is exposed at `GET /api/v1/intelligence/ecb/payment-fraud`.
- **INTERPOL:** global financial-fraud threat-assessment context. It is qualitative/global intelligence, not a standardized country-level incident dataset.

The same page contains the actual Render hosting region, API health, required model-asset status and browser-measured API response time. There is no second infrastructure globe.

**Interpretation:** These source layers retain their own meanings, geographic coverage and reporting periods; they are not added into one score. UNODC observations describe offences recorded by national authorities, not every fraud event or real-time transactions. IC3 complainant country is not necessarily the crime location. ECB figures apply only to the selected payment series and available European reference areas. INTERPOL threat findings are not per-country counts. Singapore identifies the Render hosting region only.

The Fraud Operations Center, transaction explorer, explainability and graph/model workspaces remain based on the existing synthetic PaySim model research outputs. Public country-level aggregates do not contain the 21 model-ready transaction features and labels needed to evaluate or execute the trained XGBoost/GraphSAGE models. They are not substituted into those transaction-level pages. No authorized live bank, card-network or payment-provider feed is connected.

---

## Architecture

\`\`\`text
FraudShield-AI/
├── backend/
│   ├── api/main.py                 # FastAPI application and API routes
│   ├── api/public_intelligence.py  # Cached UNODC public-statistics integration
│   ├── requirements-render.in      # Compact production dependency input
│   └── requirements-render.lock    # Locked Render runtime dependencies
├── frontend/
│   ├── src/App.jsx                 # React application and workspace navigation
│   ├── src/GlobalFraudIntelligencePage.jsx # 3D globe and country intelligence profiles
│   ├── src/global-intelligence.css # Public intelligence workspace styling
│   ├── public/data/world-countries-110m.geojson # Natural Earth country boundaries
│   ├── src/App.css                 # Base component layout
│   ├── src/design-system.css       # Shared component design tokens
│   ├── src/premium-redesign.css    # Earlier premium visual layer
│   ├── src/product-ui.css          # Intermediate visual refinements
│   ├── src/soc-theme.css           # Dark SOC financial operations theme
│   └── src/soc-interactions.css    # Insights, dialogs and responsive interactions
├── deployment/
│   ├── assets/                     # Selected sanitized public demo assets
│   └── assets-manifest.json        # Asset size/schema/row metadata
├── Dockerfile                      # Multi-stage React + FastAPI image
├── render.yaml                     # Render Blueprint (Free web service)
└── README.md
\`\`\`

### Technology

- **Frontend:** React, Vite, Tailwind CSS, Framer Motion, Lucide React
- **Interface direction:** Dark SOC-style financial fraud operations workspace with account-network topology, model-signal monitoring and risk-ranked test records
- **Visualization:** Apache ECharts, Cytoscape.js, globe.gl (pinned CDN build)
- **Geographic data:** Natural Earth 1:110m Admin-0 country boundaries (public domain)
- **Public intelligence:** UNODC Other Crimes API, FBI IC3 2025 report tables, ECB PAY API and INTERPOL 2026 threat-assessment context
- **API:** FastAPI, Uvicorn, Pydantic
- **Data/query:** DuckDB, PyArrow/Parquet
- **ML:** XGBoost, scikit-learn, NumPy, SHAP
- **Deployment:** Docker, Render

---

## Run locally

### 1. Clone the repository

\`\`\`bash
git clone https://github.com/gagankaushik07/FraudShield-AI.git
cd FraudShield-AI
\`\`\`

The deployable demo assets are included under \`deployment/assets/\`. The full raw and processed research datasets are not included.

### 2. Start the FastAPI backend

Use Python 3.12 and create an isolated environment:

\`\`\`bash
python3.12 -m venv .venv-render
source .venv-render/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements-render.lock
\`\`\`

Configure the runtime and start the API:

\`\`\`bash
export FRAUDSHIELD_ENV=development
export FRAUDSHIELD_GRAPH_ID_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export FRAUDSHIELD_DUCKDB_MEMORY_LIMIT=128MB
export FRAUDSHIELD_DUCKDB_THREADS=1
uvicorn backend.api.main:app --host 0.0.0.0 --port 8000
\`\`\`

Check health at [http://localhost:8000/api/health](http://localhost:8000/api/health).

### 3. Start the React frontend

In a second terminal:

\`\`\`bash
cd frontend
npm ci
npm run dev -- --host 0.0.0.0
\`\`\`

Open [http://localhost:5173](http://localhost:5173). The Vite development server proxies \`/api\` requests to the local FastAPI service on port 8000.

### 4. Build the frontend

\`\`\`bash
cd frontend
npm run build
npm run lint
\`\`\`

---

## API surface

| Endpoint | Description |
|---|---|
| \`GET /api/health\` | Required artifact health |
| \`GET /api/v1/overview\` | Evaluation overview |
| \`GET /api/v1/model\` | Selected model metadata |
| \`GET /api/v1/metrics\` | Aggregate held-out test metrics |
| \`GET /api/v1/transactions\` | Bounded, filterable test prediction records |
| \`GET /api/v1/transactions/{test_row_index}\` | One test prediction record |
| \`POST /api/v1/score\` | Score supplied model-ready features |
| \`GET /api/v1/explainability/global\` | Global TreeSHAP summary |
| \`GET /api/v1/explainability/local\` | Bounded local TreeSHAP examples |
| \`GET /api/v1/graph/summary\` | Graph asset and model summary |
| \`GET /api/v1/graph/network\` | Bounded, risk-ranked graph response |
| \`GET /api/v1/intelligence/coverage\` | Country and year coverage in the UNODC report |
| \`GET /api/v1/intelligence/countries\` | Country-level fraud or cyber-fraud map data |
| \`GET /api/v1/intelligence/countries/{iso3}\` | Counts, rates and history for one ISO-3 country |

Full interactive schemas are available in the [Swagger UI](https://fraudshield-ai-dq52.onrender.com/docs).

---

## Deployment

The hosted demo is built as one Docker web service: Vite compiles the React frontend, and FastAPI serves the static build and API from the same process.

The repository's \`render.yaml\` configures:
- Render Web Service using Docker
- Free instance plan
- Singapore region
- \`/api/health\` health check
- Automatic deploys disabled
- Generated \`FRAUDSHIELD_GRAPH_ID_SECRET\`
- DuckDB memory and thread limits

The Free service may spin down after inactivity and the first request after a sleep can be delayed. Its filesystem is ephemeral; the demo assets are included in the Docker image. No paid instance is required by the current Blueprint.

To publish a new version, push the approved changes to the configured branch and trigger a manual deployment from the Render dashboard.

---

## Responsible use and limitations

### Suspected real-world cyber-financial fraud in India

FraudShield AI is not a reporting service and cannot inspect a visitor's personal transactions. If someone suspects an actual cyber-financial fraud, they should contact their bank through its official channel and use the Government of India's National Cyber Crime Reporting Portal. The portal currently lists **1930** for financial cyber-fraud reporting: [cybercrime.gov.in](https://cybercrime.gov.in/).

- This is a research demonstration built on synthetic PaySim data, not real customer records.
- No bank, payment processor or live account is connected.
- The public transaction and graph explorers withhold individual ground-truth labels.
- The public demo has no visitor login, personal account dashboard, camera-based account scan or bank/payment integration.
- Graph IDs are pseudonymized for the public demo; this is not a substitute for a production privacy architecture.
- Investigation statuses and notes are temporary in-memory page state; they are cleared when leaving the page or reloading and are not saved to a backend.
- The scoring endpoint requires model-ready engineered features; it does not transform raw transaction histories.
- Model scores are estimates, not confirmed fraud outcomes.
- Do not submit passwords, PINs, OTPs, card numbers or other sensitive financial credentials.
- Do not use the application alone to block accounts, accuse people or promise fund recovery.

## Research roadmap

1. Continue independent benchmarking with IEEE-CIS.
2. Extend graph experiments with additional public research datasets.
3. Improve model calibration and robustness analysis.
4. Improve analyst-oriented graph investigation workflows.
5. Add persistent, authenticated case management only with an appropriate secure backend.
6. Prepare a reproducible research report and conference manuscript.

---

**FraudShield AI — Detect. Investigate. Explain.**

Academic AI and Data Science research project.
