# 🏥 ReadmissionIQ: Healthcare Analytics & Readmission Risk Prediction Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-green?style=for-the-badge&logo=lightgbm&logoColor=white)](https://lightgbm.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

An end-to-end clinical data analytics and machine learning solution built to predict 30-day hospital readmission risks in diabetic patients across 130 US hospitals. **ReadmissionIQ** integrates data audit, automated cleaning, hypothesis testing, predictive LightGBM modeling, and an interactive Flask web interface for clinical decision support.

---

## 🌟 Key Features

- **🔍 Clinical Data Audit & Cleaning**: Automated identification and treatment of missing data, impossible discharge dispositions (e.g., Hospice/Expired), and high-cardinality features.
- **📊 Interactive Exploratory Data Analysis (EDA)**: Dynamic charts analyzing patient age distributions, admission types, diagnostic categories, and readmission patterns.
- **🧪 Statistical Hypothesis Testing**: Rigorous Chi-Square and t-tests evaluating clinical hypothesis metrics (e.g., number of inpatient visits vs. readmission rate).
- **🤖 LightGBM Machine Learning Model**: Optimized ensemble classifier predicting binary readmission risk (`<30 days`) with feature importance analysis.
- **💻 Interactive Flask Clinical App**: Responsive web interface allowing clinicians to input patient metrics and obtain real-time readmission risk scores with risk stratification.

---

## 📸 Web Interface Previews

> [!TIP]
> *Replace the placeholder image links below with your web interface screenshots once captured.*

### 1. Executive Dashboard & Overview
```
+-----------------------------------------------------------------------+
|  [ Screenshot Placeholder: Main Dashboard & Clinical Overview ]        |
|  healthcare_app/static/screenshots/dashboard.png                      |
+-----------------------------------------------------------------------+
```

### 2. Exploratory Analytics & Data Insights
```
+-----------------------------------------------------------------------+
|  [ Screenshot Placeholder: EDA & Statistical Distributions ]           |
|  healthcare_app/static/screenshots/eda_dashboard.png                 |
+-----------------------------------------------------------------------+
```

### 3. Patient Readmission Predictor
```
+-----------------------------------------------------------------------+
|  [ Screenshot Placeholder: Patient Risk Prediction Form & Results ]   |
|  healthcare_app/static/screenshots/predictor.png                      |
+-----------------------------------------------------------------------+
```

### 4. Model Evaluation & Benchmarks
```
+-----------------------------------------------------------------------+
|  [ Screenshot Placeholder: Model Performance Metrics & Feature Charts ] |
|  healthcare_app/static/screenshots/model_eval.png                     |
+-----------------------------------------------------------------------+
```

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
│   ├── static/                # CSS styles, assets, & screenshot placeholders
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
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## ⚙️ Quick Start & Installation

### Prerequisites
- Python 3.10 or higher
- Git

### 1. Clone Repository & Setup Virtual Environment
```bash
git clone https://github.com/Aum-gajjar/ReadmissionIQ-healthcare-analytics.git
cd ReadmissionIQ-healthcare-analytics

# Create and activate virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Mac/Linux:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
python healthcare_app/app.py
```
Open your browser and navigate to `http://127.0.0.1:5000` to interact with the platform.

---

## 📈 Model Performance & Technology Stack

| Component | Technology | Description |
|---|---|---|
| **Language** | Python 3.10+ | Core language for data engineering & web backend |
| **Data Processing** | Pandas, NumPy, Scikit-Learn | Clinical feature extraction & preprocessing pipelines |
| **Machine Learning** | LightGBM, XGBoost, Imbalanced-Learn | Gradient boosting classifier with SMOTE / class weighting |
| **Web Framework** | Flask, HTML5, Vanilla CSS | Lightweight interactive dashboard & REST endpoints |
| **Visualizations** | Matplotlib, Seaborn | Statistical visualization & exploratory charts |

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for details.
