# 🏠 Advanced House Price Prediction

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-FF6600?style=for-the-badge&logo=xgboost&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**An end-to-end machine learning project predicting residential property prices using XGBoost with a live interactive Streamlit dashboard.**

[🚀 Live Demo](https://house-price-prediction-ly94texday9tgcrh93mgvi.streamlit.app/)

</div>

---

## 📌 Business Problem

Real estate valuation is a complex, high-stakes problem. Traditional appraisal methods are slow, subjective, and struggle to capture non-linear interactions between dozens of property features from structural attributes to environmental quality scores. 

This project delivers a **data-driven pricing engine** that:
- Ingests 19 property features spanning structure, location, and environment
- Models complex, non-linear feature interactions using gradient boosting
- Provides instant price estimates with a ±8% confidence interval
- Surfaces feature importances to explain *why* a property is priced as it is

---

## 🎯 Model Performance

| Metric | Value |
|--------|-------|
| **R² Score** | ≥ 0.95 |
| **MAE** | ~$12,000 |
| **RMSE** | ~$18,000 |
| **MAPE** | ~4.5% |
| **CV R² (5-fold)** | 0.95 ± 0.01 |

---

## 🗂️ Project Structure

```
house-price-prediction/
│
├── data/
│   └── house_prices.csv        # Generated synthetic dataset (5,000 rows)
│
├── reports/
│   └── metrics.json            # Model evaluation report (auto-generated)
│
├── data_gen.py                 # Synthetic dataset generator
├── train_model.py              # Model training & evaluation pipeline
├── app.py                      # Streamlit prediction dashboard
│
├── model.pkl                   # Saved trained pipeline (auto-generated)
├── feature_names.pkl           # Ordered feature list (auto-generated)
│
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## ⚙️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **ML Model** | XGBoost 2.0 | Gradient-boosted regression |
| **Pipeline** | scikit-learn | Preprocessing + model encapsulation |
| **Data** | NumPy / Pandas | Dataset generation & manipulation |
| **Serialisation** | joblib | Model persistence |
| **Dashboard** | Streamlit | Interactive prediction UI |
| **Deployment** | Streamlit Cloud | Live public URL |

---

## 🧠 Methodology

### Data Pipeline

```
data_gen.py          train_model.py              app.py
──────────           ──────────────              ──────
Synthetic       →    Load CSV            →    Load model.pkl
dataset gen              ↓                          ↓
(19 features,        Train/Test Split         Accept user inputs
 5,000 rows,             ↓                          ↓
 non-linear          StandardScaler           Preprocess features
 price model)        + XGBRegressor                 ↓
                         ↓                    model.predict()
                     Evaluate (R², MAE,             ↓
                     RMSE, MAPE, 5-CV)        Display price +
                         ↓                    confidence interval
                     Save model.pkl
```

### Feature Engineering Highlights
- **Non-linear price scaling**: `sqft²` term captures diminishing returns on size
- **Interaction effects**: `sqft × neighborhood_rating` and `dist_to_center × crime_rate`
- **Age depreciation + renovation premium**: dual age terms
- **Prestige multiplier**: neighborhood rating scales overall price multiplicatively

### Why XGBoost Over Linear Regression?

| Criterion | Linear Regression | XGBoost |
|-----------|------------------|---------|
| **Non-linearity** | ❌ Cannot model | ✅ Handles naturally |
| **Feature interactions** | ❌ Needs manual engineering | ✅ Learned automatically |
| **Outlier robustness** | ❌ Sensitive | ✅ Tree-based, robust |
| **Missing values** | ❌ Needs imputation | ✅ Native support |
| **Regularisation** | Ridge/Lasso only | ✅ L1 + L2 + tree depth |
| **Typical R² on this data** | ~0.75–0.80 | **~0.95+** |

---
### Prerequisites
- Python 3.11+
- Git
---

### 🛠️ Technical Challenges & Lessons Learned
Building and deploying this project taught me that the transition from a local development environment to a production cloud environment is rarely seamless.

-Handling Dependency Conflicts: I encountered build failures in the cloud caused by unnecessary image-processing libraries like Pillow. I learned to audit and clean my requirements.txt to keep the environment lightweight and stable.

-Cloud Deployment Optimization: Initially, the application struggled with slow deployment times due to rigid version pinning of heavy libraries. By simplifying my requirements.txt to use the most compatible versions, I significantly improved the build speed and deployment success rate.

-Debugging Iteration: I learned the importance of monitoring live deployment logs to identify exact error points. This project reinforced the value of a clean, minimal dependency structure for maintainable machine learning applications.

---

## 📈 Future Improvements

- [ ] SHAP explainability plots (Shapley values per prediction)
- [ ] Real dataset integration (Zillow API / Kaggle housing data)
- [ ] Geospatial visualisation with Folium/Plotly maps
- [ ] REST API with FastAPI for production serving

---

## 👤 Author **Srinchana R Gowda** - [LinkedIn Profile](https://www.linkedin.com/in/srinchana-gowda-b14896410)

Built as a portfolio project demonstrating end-to-end ML engineering skills from data generation and model training to production deployment.

---

## 📄 License

This project is licensed under the MIT License.
