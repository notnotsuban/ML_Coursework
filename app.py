import streamlit as st
import numpy as np
import pandas as pd
import joblib
import re
from datetime import date

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="Olist Multi-Task Analytics",
    page_icon="🛒",
    layout="wide"
)

# =============================================================================
# STYLING
# =============================================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 2px solid rgba(255,255,255,0.08);
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.04em;
        padding: 0.6rem 1.6rem;
        border-radius: 8px 8px 0 0;
        color: rgba(255,255,255,0.4);
        background: transparent;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        color: #f0c040 !important;
        background: rgba(240,192,64,0.07) !important;
        border-bottom: 2px solid #f0c040 !important;
    }

    .banner {
        background: linear-gradient(100deg, #0d1b2a 0%, #1b3a4b 100%);
        border: 1px solid rgba(240,192,64,0.18);
        border-radius: 14px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.8rem;
    }
    .banner h1 {
        font-size: 1.55rem !important;
        margin: 0 0 0.25rem 0 !important;
        color: #fff !important;
    }
    .banner p { color: rgba(255,255,255,0.48); margin: 0; font-size: 0.87rem; }

    .section-label {
        font-family: 'Syne', sans-serif;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: #f0c040;
        margin: 1.4rem 0 0.2rem 0;
    }

    .result-card {
        border-radius: 14px;
        padding: 1.8rem 1.5rem;
        text-align: center;
        margin-top: 1.2rem;
        border: 1px solid rgba(255,255,255,0.06);
    }
    .card-delivery  { background: linear-gradient(135deg, #0f2027, #203a43, #2c5364); }
    .card-positive  { background: linear-gradient(135deg, #0d2b1a, #174a2c, #1a5c33); }
    .card-negative  { background: linear-gradient(135deg, #2b0d0d, #4a1616, #5c1c1c); }

    .result-number {
        font-family: 'Syne', sans-serif;
        font-size: 4rem;
        font-weight: 800;
        color: #f0c040;
        line-height: 1;
    }
    .result-emoji  { font-size: 3.2rem; line-height: 1; }
    .result-sentiment {
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.1;
        margin-top: 0.3rem;
    }
    .positive-text { color: #4ade80; }
    .negative-text { color: #f87171; }
    .result-sub {
        font-size: 0.75rem;
        color: rgba(255,255,255,0.45);
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-top: 0.55rem;
    }
    .result-detail {
        font-size: 0.83rem;
        color: rgba(255,255,255,0.38);
        margin-top: 0.5rem;
    }

    .stButton > button {
        background: #f0c040;
        color: #0f1f2a;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 2rem;
        width: 100%;
        margin-top: 1rem;
        transition: opacity 0.18s;
    }
    .stButton > button:hover { opacity: 0.82; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# BANNER
# =============================================================================

st.markdown("""
<div class="banner">
    <h1>🛒 Olist Multi-Task Analytics</h1>
    <p>MSc AI — Machine Learning Coursework &nbsp;|&nbsp;
       Task 1: Sentiment Classification &nbsp;·&nbsp; Task 2: Delivery Time Regression</p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# LOAD MODELS
# =============================================================================

@st.cache_resource
def load_all_models():
    sentiment_vectorizer = joblib.load('sentiment_vectorizer.pkl')
    sentiment_model      = joblib.load('sentiment_model.pkl')
    delivery_pipeline    = joblib.load('delivery_model_v3.pkl')
    encoding_maps        = joblib.load('encoding_maps.pkl')
    return sentiment_vectorizer, sentiment_model, delivery_pipeline, encoding_maps

try:
    sentiment_vectorizer, sentiment_model, delivery_pipeline, encoding_maps = load_all_models()
except FileNotFoundError as e:
    st.error(
        f"⚠️ Model files not found. Place all four `.pkl` files in the same "
        f"folder as `app.py`.\n\nMissing: `{e}`"
    )
    st.stop()

# =============================================================================
# TEXT CLEANING — mirrors clean_text() from the training notebook exactly
# =============================================================================

try:
    import nltk
    from nltk.corpus import stopwords
    nltk.download('stopwords', quiet=True)
    PT_STOPWORDS = set(stopwords.words('portuguese'))
except Exception:
    PT_STOPWORDS = set()

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-záàâãéèêíïóôõöúçñ ]', '', text)
    words = [w for w in text.split() if w not in PT_STOPWORDS]
    return " ".join(words)

# =============================================================================
# CONSTANTS
# =============================================================================

BRAZIL_STATES = sorted([
    'AC','AL','AM','AP','BA','CE','DF','ES','GO','MA','MG','MS','MT',
    'PA','PB','PE','PI','PR','RJ','RN','RO','RR','RS','SC','SE','SP','TO'
])

DISTANCE_OPTIONS = {
    'Very Near  (0 – 100 km)':    'very_near',
    'Near       (100 – 300 km)':  'near',
    'Medium     (300 – 600 km)':  'medium',
    'Far        (600 – 1000 km)': 'far',
    'Very Far   (1000+ km)':      'very_far',
}

DIST_KM_MID = {
    'very_near': 50, 'near': 200, 'medium': 450, 'far': 800, 'very_far': 2000
}

# =============================================================================
# TABS
# =============================================================================

tab1, tab2 = st.tabs([
    "💬  Task 1 — Sentiment Analysis",
    "📦  Task 2 — Delivery Prediction"
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — SENTIMENT
# ─────────────────────────────────────────────────────────────────────────────

with tab1:
    st.markdown("### Predict Review Sentiment")
    st.markdown(
        "Enter a customer review in **Portuguese** (the model was trained on "
        "Olist Portuguese reviews — Portuguese inputs give the most accurate results)."
    )

    review_text = st.text_area(
        "Customer Review",
        placeholder='e.g. "O produto chegou antes do prazo, estou muito satisfeito!"',
        height=150,
        label_visibility="collapsed"
    )
    st.caption(
        "ℹ️ Classifies as **Positive** (4–5 ★) or **Negative** (1–2 ★). "
        "Neutral 3-star reviews were excluded from training."
    )

    if st.button("Predict Sentiment", key="btn_sentiment"):
        if not review_text.strip():
            st.warning("Please enter a review before predicting.")
        else:
            cleaned    = clean_text(review_text)
            vectorized = sentiment_vectorizer.transform([cleaned])
            prediction = sentiment_model.predict(vectorized)[0]
            proba      = sentiment_model.predict_proba(vectorized)[0]

            is_positive = (prediction == 1)
            confidence  = proba[1] if is_positive else proba[0]
            card_class  = "card-positive" if is_positive else "card-negative"
            label_class = "positive-text" if is_positive else "negative-text"
            emoji       = "😊" if is_positive else "😞"
            label       = "Positive" if is_positive else "Negative"
            star_range  = "4 – 5 ★" if is_positive else "1 – 2 ★"

            st.markdown(f"""
            <div class="result-card {card_class}">
                <div class="result-emoji">{emoji}</div>
                <div class="result-sentiment {label_class}">{label}</div>
                <div class="result-sub">Predicted Sentiment</div>
                <div class="result-detail">
                    Confidence: {confidence:.1%} &nbsp;|&nbsp; Corresponds to: {star_range}
                </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("Model & preprocessing details"):
                st.markdown(f"""
                | | |
                |---|---|
                | **Model** | Logistic Regression + TF-IDF (5,000 features) |
                | **Preprocessing** | Lowercase → remove punctuation/numbers → remove Portuguese stopwords |
                | **Confidence** | Negative {proba[0]:.3f} · Positive {proba[1]:.3f} |
                | **Cleaned input** | `{cleaned[:250]}{"..." if len(cleaned) > 250 else ""}` |
                """)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — DELIVERY PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

with tab2:
    st.markdown("### Predict Delivery Time")
    st.markdown("Fill in the order details below to estimate how many days delivery will take.")

    st.markdown('<p class="section-label">📍 Geography</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        customer_state = st.selectbox("Customer State", BRAZIL_STATES,
                                       index=BRAZIL_STATES.index('SP'))
    with col2:
        distance_label = st.selectbox("Distance Band", list(DISTANCE_OPTIONS.keys()))

    st.markdown('<p class="section-label">🛍️ Order Details</p>', unsafe_allow_html=True)
    col3, col4 = st.columns(2)
    with col3:
        price = st.number_input("Product Price (R$)", min_value=0.0, value=150.0, step=10.0)
    with col4:
        freight_value = st.number_input("Freight Value (R$)", min_value=0.0, value=20.0, step=1.0)

    st.markdown('<p class="section-label">📦 Product Details</p>', unsafe_allow_html=True)
    col5, col6 = st.columns(2)
    with col5:
        product_weight_g   = st.number_input("Weight (g)",   min_value=0, value=500,  step=50)
    with col6:
        product_volume_cm3 = st.number_input("Volume (cm³)", min_value=0, value=1000, step=100)

    category_list    = encoding_maps.get('category_list', ['unknown'])
    product_category = st.selectbox("Product Category", sorted(category_list))

    st.markdown('<p class="section-label">🏪 Seller</p>', unsafe_allow_html=True)
    seller_id = st.text_input(
        "Seller ID (leave blank if unknown)",
        placeholder="e.g. 6560211a19b47992c3666cc44a7e94be"
    )

    st.markdown('<p class="section-label">🗓️ Purchase & Dispatch</p>', unsafe_allow_html=True)
    col7, col8 = st.columns(2)
    with col7:
        purchase_date = st.date_input("Purchase Date", value=date.today())
    with col8:
        dispatch_days = st.slider(
            "Seller Dispatch Days", min_value=0, max_value=30, value=2,
            help="Days between order approval and handoff to the carrier"
        )

    if st.button("Estimate Delivery Time", key="btn_delivery"):
        enc         = encoding_maps
        global_mean = enc['global_mean']
        bucket_key  = DISTANCE_OPTIONS[distance_label]

        # Resolve encodings — fall back to global mean for unseen values
        state_target_enc    = enc['state_means'].get(customer_state, global_mean)
        seller_target_enc   = (enc['seller_means'].get(seller_id.strip(), global_mean)
                               if seller_id.strip() else global_mean)
        category_target_enc = enc['category_means'].get(product_category, global_mean)
        distance_bucket_enc = float(enc['bucket_means'].get(bucket_key, global_mean))

        # Approximate distance for interaction term
        dist_km_approx         = DIST_KM_MID[bucket_key]
        weight_dist_interaction = product_weight_g * dist_km_approx

        # Cyclical date features
        dt        = pd.Timestamp(purchase_date)
        day_sin   = np.sin(2 * np.pi * dt.dayofweek / 7)
        day_cos   = np.cos(2 * np.pi * dt.dayofweek / 7)
        month_sin = np.sin(2 * np.pi * dt.month / 12)
        month_cos = np.cos(2 * np.pi * dt.month / 12)

        # Days to Christmas
        xmas = pd.Timestamp(year=dt.year, month=12, day=25)
        if dt > xmas:
            xmas = pd.Timestamp(year=dt.year + 1, month=12, day=25)
        days_to_xmas = (xmas - dt).days

        # Feature row — column order must match final_features in the notebook
        features = pd.DataFrame([{
            'price':                   price,
            'freight_value':           freight_value,
            'product_weight_g':        product_weight_g,
            'product_volume_cm3':      product_volume_cm3,
            'dispatch_days':           float(dispatch_days),
            'day_sin':                 day_sin,
            'day_cos':                 day_cos,
            'month_sin':               month_sin,
            'month_cos':               month_cos,
            'weight_dist_interaction': weight_dist_interaction,
            'state_target_enc':        state_target_enc,
            'distance_bucket_enc':     distance_bucket_enc,
            'days_to_xmas':            float(days_to_xmas),
            'seller_target_enc':       seller_target_enc,
            'category_target_enc':     category_target_enc,
        }])

        prediction = float(delivery_pipeline.predict(features)[0])
        prediction = max(1.0, prediction)

        mae_days = 2.76   # from model evaluation
        low  = max(1, round(prediction - mae_days))
        high = round(prediction + mae_days)

        st.markdown(f"""
        <div class="result-card card-delivery">
            <div class="result-number">{prediction:.1f}</div>
            <div class="result-sub">Estimated Days to Delivery</div>
            <div class="result-detail">
                Likely range: {low} – {high} days &nbsp;|&nbsp; ±{mae_days} day model MAE (R² = 0.61)
            </div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("Feature breakdown & encoding sources"):
            st.dataframe(
                features.T.rename(columns={0: "value"}).round(4),
                use_container_width=True
            )
            seller_status = (
                "ID matched in training data"
                if seller_id.strip() in enc['seller_means']
                else "unknown seller → global mean used"
            )
            st.markdown(f"""
            **Encoding sources:**
            - State `{customer_state}` → avg delivery: **{state_target_enc:.2f} days**
            - Distance band `{bucket_key}` → avg delivery: **{distance_bucket_enc:.2f} days**
            - Category `{product_category}` → avg delivery: **{category_target_enc:.2f} days**
            - Seller: {seller_status}
            """)
