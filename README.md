# EduPro: Learner Intelligence & Personalization Engine

An end-to-end machine learning platform for unsupervised learner segmentation and cluster-aware course recommendations for EduPro Online Platform.

## Live Demo

[Open the EduPro Learner Intelligence dashboard](https://edupro-online.onrender.com/)

---

## 📌 Project Overview
Online education platforms host diverse learner demographics with varying motivations, proficiency levels, and budgets. Standard global course recommendations fail to optimize learner engagement and retention.

This project delivers:
1. **Multidimensional Feature Engineering:** Aggregates transactional telemetry into engagement, preference, and behavioral vectors.
2. **Unsupervised Learner Segmentation:** K-Means and Hierarchical Clustering identifying 4 actionable learner personas (*Foundational & Budget Learners*, *Advanced Domain Specialists*, *Intermediate Skill Builders*, *Career Up-skillers*).
3. **Cluster-Aware Hybrid Recommendation Engine:** Fuses content-based vector similarity, cluster collaborative affinity, and quality weighting.
4. **Streamlit Interactive Dashboard:** Real-time persona visualization, learner profile explorer, and adaptive course recommendations.

---

## 📂 Repository Structure

```
EDU_PRO_ONLINE/
├── Data/                              # Source datasets (Users, Courses, Transactions, Teachers)
│   ├── EduPro Online Platform.xlsx - Courses.csv
│   ├── EduPro Online Platform.xlsx - Teachers.csv
│   ├── EduPro Online Platform.xlsx - Transactions.csv
│   └── EduPro Online Platform.xlsx - Users.csv
├── src/                               # Modular source code
│   ├── __init__.py
│   ├── config.py                      # Paths and model constants
│   ├── data_loader.py                 # Ingestion & schema validation
│   ├── feature_engineering.py         # Learner feature aggregation
│   ├── clustering.py                  # K-Means, Hierarchical & PCA pipeline
│   ├── recommender.py                 # Hybrid recommendation engine
│   └── evaluation.py                  # System validation metrics
├── app/                               # Streamlit web application
│   └── main.py
├── artifacts/                         # Processed feature tables and metadata
├── models/                            # Serialized ML models and scalers
├── requirements.txt                   # Project dependencies
├── run_pipeline.py                    # Master pipeline runner
└── README.md
```

---

## 🚀 Quickstart Guide

### 1. Environment Setup
Create and activate a virtual environment, then install dependencies:
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Machine Learning Pipeline
Execute the full data ingestion, feature engineering, clustering, and evaluation pipeline:
```bash
python run_pipeline.py
```

### 3. Launch the Interactive Dashboard
Launch the interactive Streamlit application:
```bash
streamlit run app/main.py
```
Open your browser at `http://localhost:8501`.

### Deploy on Render
This repository includes a Render Blueprint in `render.yaml`, configured for Render's free web-service plan. Free web services can spin down when idle, so the first request after inactivity may take longer. Render will install `requirements.txt` and run Streamlit on the assigned port. The first launch may retrain clustering artifacts if they are missing or were created from different source data.

### Optional Render PostgreSQL
Create a PostgreSQL database in Render and set `DATABASE_URL` on the web service to its internal connection URL. When configured, the app creates the required tables and seeds an empty database from the bundled CSV files on first use. If `DATABASE_URL` is unset, the app continues to load the CSV files. Keep the connection URL in Render environment settings, not in source control.

Render's free PostgreSQL databases expire after 30 days. Choose a paid database plan if you need long-term persistent database storage.

---

## 📊 Evaluation

`python run_pipeline.py` reports clustering metrics and recommendation metrics from a temporal holdout. For each sampled learner, the latest dated enrollment is held out; recommendations are built from their earlier transaction history and compared against that held-out course. Cluster assignments are fixed from the generated clustering artifact, so this is a useful offline check, not a fully isolated end-to-end benchmark.

The report includes hit rate/recall at 5, precision at 5, catalog coverage, and mean recommended-course rating. These are offline proxies: they do not establish causal engagement or retention improvements. The dashboard refreshes clustering artifacts when their source-data signature is stale.

---

## 👥 Authors & Acknowledgments
- **Tanay Dashore** —Unified Mentor Project.
