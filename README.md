# 🏥 ReadmissionIQ: Healthcare Analytics & Readmission Risk Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-green?style=for-the-badge&logo=lightgbm&logoColor=white)](https://lightgbm.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

An end-to-end clinical data analytics and machine learning platform built using the Diabetes 130-US Hospitals dataset to identify patients at high risk of 30-day hospital readmission across 130 US hospitals.

---

## 📊 Headline Metrics (Recall / AUC First)

| Model | Recall (`<30` Days) | ROC-AUC | PR-AUC |
|---|---|---|---|
| **XGBoost Classifier** | **0.5466** | **0.6804** | **0.2403** |
| **LightGBM Classifier** | **0.5435** | **0.6745** | **0.2403** |

> 💡 **Clinical Evaluation Strategy**: Positive class prevalence is `~11.2%` (`<30` readmission). Because undetected high-risk patients carry significant clinical consequences, evaluation prioritized **Recall**, **PR-AUC**, and **ROC-AUC** over plain accuracy.

---

## 💡 Why This Project Matters

- **Healthcare Impact**: Hospital readmissions increase patient risk and medical costs. Early risk identification enables targeted post-discharge care.
- **Imbalanced Data Challenge**: The dataset is highly imbalanced (`~11%` positive class), requiring specialized sampling techniques (SMOTE / class weighting) and custom metric evaluation.
- **End-to-End Delivery**: Combines data auditing, automated cleaning, exploratory analysis, hypothesis testing, predictive modeling, and an interactive Flask clinical decision-support app.

---

## 🛠️ My Contribution

- **Exploratory Data Analysis (EDA)**: Conducted bivariate and multivariate statistical analyses to isolate key readmission drivers (prior inpatient visits, discharge disposition).
- **Data Cleaning & Engineering Pipeline**: Developed automated data cleaning scripts treating missing values (`?`), removing expired/hospice cases, and encoding clinical features.
- **Flask Web Application Architecture**: Built the responsive multi-page Flask application (analytics dashboards, model evaluation views, and patient risk predictor).
- **Interactive Risk Predictor Workflow**: Implemented real-time form inputs and model inference pipelines to output patient readmission risk scores and risk tiers.
- **Model Validation & Imbalance Handling**: Evaluated models focusing on **Recall**, **ROC-AUC**, and **PR-AUC** to maximize detection of high-risk patients.

---

## ⚡ Key Results (Quick Recruiter View)

- **Primary Risk Signal**: Prior inpatient hospital visits (`number_inpatient`) is the strongest single predictor of 30-day readmission.
- **Best Deployment Candidate**: LightGBM and XGBoost demonstrated optimal balance of high recall and fast inference times.
- **Practical Clinical Focus**: Maximized recall for high-risk patients while establishing threshold tuning to manage false positives.

---

## 📸 Web Interface Previews

### 1. Executive Dashboard
![Executive Dashboard](healthcare_app/static/screenshots/main_dashboard.png)

### 2. Exploratory Analytics & Data Insights
![EDA Dashboard](healthcare_app/static/screenshots/eda.png)

### 3. Patient Readmission Risk Predictor
![Patient Risk Predictor](healthcare_app/static/screenshots/predictor.png)

### 4. Model Evaluation & Benchmarks
![Model Performance](healthcare_app/static/screenshots/model_eval.png)

---

## 🏗️ Project Architecture

```
ReadmissionIQ-healthcare-analytics/
├── data/
│   ├── raw/                   # Raw diabetic patient dataset & mappings
│   └── processed/             # Cleaned & transformed clinical datasets
├── docs/                      # Project proposals & clinical data dictionaries
├── healthcare_app/            # Flask Web Application
│   ├── app.py                 # Main Flask application entry point
│   ├── static/                # CSS styles, assets, & screenshots
│   ├── templates/             # Jinja2 HTML5 responsive UI views
│   └── utils/                 # Data loaders, model evaluation, & helpers
├── models/                    # Serialized LightGBM classifier & preprocessor
├── notebooks/                 # Sequential analysis Jupyter Notebooks
│   ├── 01_data_audit.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_hypothesis_testing.ipynb
│   └── 05_machine_learning_models.ipynb
├── src/                       # Core python data loaders & config files
├── train_and_save_model.py    # Pipeline training & serialization script
├── .gitignore                 # Tracked file exclusions
├── LICENSE                    # MIT Open-Source License
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## ⚙️ Quick Start & Run Instructions

```bash
# Clone the repository
git clone https://github.com/Aum-gajjar/ReadmissionIQ-healthcare-analytics.git
cd ReadmissionIQ-healthcare-analytics

# Create and activate virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Mac/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the Flask Web App
python healthcare_app/app.py
```
Open your browser and navigate to `http://127.0.0.1:5000`.

---

## 👥 Project Team

- **[Souravdeep Singh](https://github.com/Souravv2412)**
- **[Aum Gajjar](https://github.com/Aum-gajjar)**
- **[Priyanka Sharma](https://github.com/Priyanka-Sharma20)**
- **[Sakshi Thakur](https://github.com/sakshiithakur26)**

---

## 📜 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.
