"""
app.py
------
Professional Streamlit dashboard for House Price Prediction.
Users input house features and receive an instant ML-powered estimate.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ── Page configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .main { background-color: #0f1117; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252840);
        border: 1px solid #3a3f5c;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    .metric-label {
        font-size: 0.78rem;
        color: #8b92a5;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #e8eaf6;
    }
    .metric-delta {
        font-size: 0.8rem;
        color: #7986cb;
        margin-top: 4px;
    }

    /* Price prediction box */
    .price-box {
        background: linear-gradient(135deg, #1a237e, #283593);
        border: 2px solid #5c6bc0;
        border-radius: 16px;
        padding: 32px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(92,107,192,0.3);
    }
    .price-label {
        font-size: 1rem;
        color: #9fa8da;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 12px;
    }
    .price-value {
        font-size: 3rem;
        font-weight: 800;
        color: #ffffff;
        text-shadow: 0 0 20px rgba(121,134,203,0.5);
    }
    .price-range {
        font-size: 0.9rem;
        color: #9fa8da;
        margin-top: 8px;
    }

    /* Section header */
    .section-header {
        font-size: 0.85rem;
        font-weight: 600;
        color: #7986cb;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        border-bottom: 1px solid #3a3f5c;
        padding-bottom: 8px;
        margin-bottom: 16px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #13151f;
        border-right: 1px solid #2a2f45;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model …")
def load_model():
    model    = joblib.load("model.pkl")
    features = joblib.load("feature_names.pkl")
    return model, features

@st.cache_data
def load_metrics():
    metrics_path = Path("reports/metrics.json")
    if metrics_path.exists():
        with open(metrics_path) as f:
            return json.load(f)
    return None


# ── Header ─────────────────────────────────────────────────────────────────────
col_logo, col_title = st.columns([1, 8])
with col_logo:
    st.markdown("# 🏠")
with col_title:
    st.markdown("## House Price Prediction Engine")
    st.caption("Powered by XGBoost · Advanced ML Pipeline · Real-time Inference")

st.divider()

# ── Load model ─────────────────────────────────────────────────────────────────
try:
    model, feature_names = load_model()
    metrics = load_metrics()
    model_loaded = True
except FileNotFoundError:
    st.error("⚠️ Model not found. Run `python data_gen.py` then `python train_model.py` first.")
    model_loaded = False
    st.stop()

# ── Model performance banner ───────────────────────────────────────────────────
if metrics:
    m = metrics["hold_out_metrics"]
    cv = metrics["cross_validation"]
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        ("R² Score",    f"{m['r2_score']:.4f}", "Variance explained"),
        ("MAE",         f"${m['mae']:,.0f}",    "Mean absolute error"),
        ("RMSE",        f"${m['rmse']:,.0f}",   "Root mean squared error"),
        ("MAPE",        f"{m['mape_pct']:.2f}%","Mean abs % error"),
        ("CV R²",       f"{cv['cv_r2_mean']:.4f} ± {cv['cv_r2_std']:.4f}", "5-fold cross-validation"),
    ]
    for col, (label, value, delta) in zip([c1,c2,c3,c4,c5], cards):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-delta">{delta}</div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)


# ── Sidebar: feature inputs ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛠️ Configure Property")
    st.markdown("Adjust sliders to describe your property and get an instant estimate.")
    st.divider()

    st.markdown('<div class="section-header">🏗️ Structure</div>', unsafe_allow_html=True)
    sqft              = st.slider("Square Footage",        500,  5000, 1800, step=50,  help="Total living area in sq. ft.")
    num_bedrooms      = st.slider("Bedrooms",              1,    6,    3,               help="Number of bedrooms")
    num_bathrooms     = st.slider("Bathrooms",             1.0,  5.0,  2.0, step=0.5,  help="Full + half bathrooms")
    garage_spaces     = st.slider("Garage Spaces",         0,    3,    1,               help="Number of car spaces in garage")
    floors            = st.slider("Number of Floors",      1,    3,    1)
    has_pool          = st.checkbox("🏊 Swimming Pool",    value=False)
    has_basement      = st.checkbox("🏚️ Basement",         value=False)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">📅 Age & Renovation</div>', unsafe_allow_html=True)
    house_age         = st.slider("House Age (years)",     0,    80,   15)
    years_since_reno  = st.slider("Years Since Renovation",0,    house_age if house_age > 0 else 1, min(5, house_age))

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">📍 Location</div>', unsafe_allow_html=True)
    dist_to_center    = st.slider("Distance to City Center (km)",  0.5, 40.0, 8.0,  step=0.5)
    dist_to_school    = st.slider("Distance to School (km)",       0.1, 10.0, 1.5,  step=0.1)
    dist_to_hospital  = st.slider("Distance to Hospital (km)",     0.5, 20.0, 5.0,  step=0.5)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">🌿 Environment & Quality</div>', unsafe_allow_html=True)
    air_quality          = st.slider("Air Quality Index",        30,  100, 72)
    noise_level          = st.slider("Noise Level (dB)",         30,  90,  50)
    green_space_pct      = st.slider("Green Space Nearby (%)",   0,   50,  20)
    neighborhood_rating  = st.slider("Neighborhood Rating",      1.0, 10.0, 7.0, step=0.1)
    crime_rate           = st.slider("Crime Rate (per 1k res.)", 1,   100, 25)
    school_rating        = st.slider("School District Rating",   1.0, 10.0, 6.5, step=0.1)
    walkability_score    = st.slider("Walkability Score",        0,   100, 55)

    predict_btn = st.button("🔍 Predict Price", type="primary", use_container_width=True)


# ── Prediction panel ───────────────────────────────────────────────────────────
input_data = pd.DataFrame([{
    "sqft":               sqft,
    "num_bedrooms":       num_bedrooms,
    "num_bathrooms":      num_bathrooms,
    "garage_spaces":      garage_spaces,
    "floors":             floors,
    "has_pool":           int(has_pool),
    "has_basement":       int(has_basement),
    "house_age":          house_age,
    "years_since_reno":   years_since_reno,
    "dist_to_center":     dist_to_center,
    "dist_to_school":     dist_to_school,
    "dist_to_hospital":   dist_to_hospital,
    "air_quality":        air_quality,
    "noise_level":        noise_level,
    "green_space_pct":    green_space_pct,
    "neighborhood_rating": neighborhood_rating,
    "crime_rate":         crime_rate,
    "school_rating":      school_rating,
    "walkability_score":  walkability_score,
}])

# Live prediction (updates on any slider change)
predicted_price = model.predict(input_data[feature_names])[0]
margin          = predicted_price * 0.08   # ±8% confidence interval

col_pred, col_insights = st.columns([2, 3])

with col_pred:
    st.markdown(f"""
    <div class="price-box">
        <div class="price-label">Estimated Market Value</div>
        <div class="price-value">${predicted_price:,.0f}</div>
        <div class="price-range">
            📉 ${predicted_price - margin:,.0f} &nbsp;–&nbsp; 📈 ${predicted_price + margin:,.0f}
            <br><small>±8% confidence interval</small>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Price per sqft
    ppsf = predicted_price / sqft
    st.metric("Price per Sq. Ft.", f"${ppsf:,.0f}")

    # Value tier
    if predicted_price < 200_000:
        tier, color = "Economy",  "🟡"
    elif predicted_price < 500_000:
        tier, color = "Mid-Range", "🟢"
    elif predicted_price < 1_000_000:
        tier, color = "Premium",   "🔵"
    else:
        tier, color = "Luxury",    "💎"
    st.metric("Value Tier", f"{color} {tier}")

with col_insights:
    st.markdown("#### 📊 Property Snapshot")
    snapshot_data = {
        "Feature": [
            "Living Area", "Bedrooms", "Bathrooms", "Garage",
            "House Age", "Dist. to Center", "Neighborhood Rating",
            "Air Quality", "School Rating", "Walkability",
        ],
        "Value": [
            f"{sqft:,} sqft", f"{int(num_bedrooms)} bd", f"{num_bathrooms} ba",
            f"{int(garage_spaces)} space(s)", f"{int(house_age)} yrs",
            f"{dist_to_center} km", f"{neighborhood_rating}/10",
            f"{air_quality}/100", f"{school_rating}/10", f"{walkability_score}/100",
        ],
    }
    st.dataframe(
        pd.DataFrame(snapshot_data),
        use_container_width=True,
        hide_index=True,
    )

    # Feature impact bar chart using importances
    if metrics and "top10_importances" in metrics:
        st.markdown("#### 🌟 Top Model Feature Importances")
        fi_df = pd.DataFrame(
            list(metrics["top10_importances"].items()),
            columns=["Feature", "Importance"]
        ).sort_values("Importance", ascending=True)
        st.bar_chart(fi_df.set_index("Feature")["Importance"], height=280)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center><small>Built with ❤️ using XGBoost + Streamlit &nbsp;|&nbsp; "
    "Advanced House Price Prediction &nbsp;|&nbsp; Portfolio Project</small></center>",
    unsafe_allow_html=True,
)
