"""House Price Prediction App. Run: streamlit run app.py"""
import json, os
import joblib
import pandas as pd
import streamlit as st
import db
from data_gen import FEATURES

BASE = os.path.dirname(__file__)
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

CSS = """
<style>
:root { --accent:#4f46e5; --accent2:#7c3aed; --card:rgba(127,127,127,.08); --border:rgba(127,127,127,.25); }
.block-container { padding-top: 2rem; max-width: 1150px; }
.hero { background: linear-gradient(135deg,var(--accent),var(--accent2)); color:#fff; padding:1.6rem 1.8rem;
        border-radius:18px; margin-bottom:1.4rem; }
.hero h1 { margin:0; font-size:1.9rem; color:#fff; }
.hero p { margin:.3rem 0 0; opacity:.9; }
.card { background:var(--card); border:1px solid var(--border); border-radius:16px; padding:1.2rem 1.4rem; }
.result { text-align:center; padding:1.6rem 1rem; border-radius:16px; border:2px solid var(--accent);
          background:linear-gradient(180deg,rgba(79,70,229,.10),rgba(124,58,237,.04)); }
.result .label { font-size:.8rem; letter-spacing:.12em; text-transform:uppercase; opacity:.7; }
.result .price { font-size:2.6rem; font-weight:800; color:var(--accent); line-height:1.2; }
.result .range { opacity:.7; font-size:.9rem; }
div.stButton > button, div[data-testid="stFormSubmitButton"] button {
  background:linear-gradient(135deg,var(--accent),var(--accent2)); color:#fff; border:0; border-radius:12px;
  padding:.6rem 1.2rem; font-weight:600; width:100%; }
@media (max-width:640px){ .hero h1{font-size:1.4rem;} .result .price{font-size:2rem;} }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
db.init_db()


@st.cache_resource
def load_model():
    path = os.path.join(BASE, "model", "model.joblib")
    if not os.path.exists(path):
        import train; train.main()
    return joblib.load(path)


@st.cache_data
def load_meta():
    with open(os.path.join(BASE, "model", "metrics.json")) as f:
        return json.load(f)


model, meta = load_model(), load_meta()

st.markdown('<div class="hero"><h1>🏠 House Price Predictor</h1>'
            '<p>Enter property details and get an instant ML-powered price estimate.</p></div>', unsafe_allow_html=True)

tab_predict, tab_history, tab_model = st.tabs(["🔮 Predict", "🗂️ History", "📊 Model info"])

with tab_predict:
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.form("predict_form"):
            c1, c2 = st.columns(2)
            area = c1.number_input("Area (sq ft)", 300, 6000, 1600, step=50, help="Total built-up area")
            age = c2.number_input("Age of property (years)", 0.0, 100.0, 10.0, step=1.0)
            c3, c4 = st.columns(2)
            beds = c3.slider("Bedrooms", 1, 8, 3)
            baths = c4.slider("Bathrooms", 1, 6, 2)
            dist = st.slider("Distance to city centre (km)", 0.5, 60.0, 8.0, step=0.5)
            c5, c6 = st.columns(2)
            garage = c5.toggle("Garage", value=True)
            furnished = c6.toggle("Furnished", value=False)
            submitted = st.form_submit_button("Predict price")
    with right:
        if submitted:
            if baths > beds + 2:
                st.warning("That's a lot of bathrooms for the bedroom count, so double-check the inputs.")
            inputs = {"area_sqft": float(area), "bedrooms": beds, "bathrooms": baths, "age_years": float(age),
                      "distance_city_km": float(dist), "garage": int(garage), "furnished": int(furnished)}
            with st.spinner("Calculating..."):
                X = pd.DataFrame([inputs])[FEATURES]
                price = float(model.predict(X)[0])
                db.save_prediction(inputs, price)
            mae = meta["results"][meta["best_model"]]["mae"]
            st.markdown(f'<div class="result"><div class="label">Estimated price</div>'
                        f'<div class="price">${price:,.0f}</div>'
                        f'<div class="range">Typical error ± ${mae:,.0f}</div></div>', unsafe_allow_html=True)
            st.caption("Saved to history.")
        else:
            st.markdown('<div class="card"><b>How it works</b><br>Fill in the form and press '
                        '<i>Predict price</i>. Each prediction is stored in a local SQLite database and shown '
                        'in the History tab.</div>', unsafe_allow_html=True)

with tab_history:
    hist = db.get_history()
    if hist.empty:
        st.info("No predictions yet. Make one in the Predict tab.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Predictions made", len(hist))
        m2.metric("Average price", f"${hist.predicted_price.mean():,.0f}")
        m3.metric("Highest price", f"${hist.predicted_price.max():,.0f}")
        show = hist.drop(columns=["id"]).rename(columns={"created_at": "Time"})
        st.dataframe(show, width="stretch", hide_index=True,
                     column_config={"predicted_price": st.column_config.NumberColumn("Predicted price", format="$%d")})
        a, b = st.columns(2)
        a.download_button("Download CSV", show.to_csv(index=False), "predictions.csv", "text/csv")
        if b.button("Clear history"):
            db.clear_history(); st.rerun()

with tab_model:
    st.subheader(f"Best model: {meta['best_model']}")
    res = pd.DataFrame(meta["results"]).T.rename(columns={"r2": "R²", "mae": "MAE", "rmse": "RMSE"})
    st.dataframe(res, width="stretch")
    st.caption(f"Trained on {meta['n_train']} rows, evaluated on {meta['n_test']} held-out rows.")
    if "importances" in meta:
        st.subheader("Feature importance")
        imp = pd.Series(meta["importances"]).sort_values()
        st.bar_chart(imp)
