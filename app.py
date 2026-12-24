import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Harga Rumah California", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
PIPELINE_PATH = BASE_DIR / "artifacts" / "best_housing_pipeline.joblib"
METADATA_PATH = BASE_DIR / "artifacts" / "housing_metadata.json"

FEATURE_DESCRIPTIONS = {
    "MedInc": "Median pendapatan blok (x $10.000)",
    "HouseAge": "Median usia rumah (tahun)",
    "AveRooms": "Rata-rata jumlah ruangan per rumah",
    "AveBedrms": "Rata-rata jumlah kamar tidur per rumah",
    "Population": "Populasi blok",
    "AveOccup": "Rata-rata penghuni per rumah",
    "Latitude": "Lintang geografis",
    "Longitude": "Bujur geografis",
}


@st.cache_resource
def load_artifacts():
    if not PIPELINE_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Pastikan artifacts/best_housing_pipeline.joblib dan "
            "artifacts/housing_metadata.json sudah tersedia."
        )
    pipeline = joblib.load(PIPELINE_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return pipeline, meta


try:
    pipeline, meta = load_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

features = meta["feature_names"]

st.title("Aplikasi Prediksi Harga Rumah California")
st.caption(
    f"Model aktif: **{meta['best_model']}** | Target: "
    f"{meta.get('target_name', 'MedHouseVal')} (satuan $100.000)"
)

with st.sidebar:
    st.header("Pengaturan Input")
    preset = st.radio("Mode input", ["Input Manual", "Rata-rata Data Latih"])
    if meta.get("metrics"):
        st.divider()
        st.subheader("Ringkasan Metrik Uji")
        st.dataframe(
            pd.DataFrame(meta["metrics"]),
            use_container_width=True,
            hide_index=True,
        )

inputs = {}
cols = st.columns(2)

for i, feat in enumerate(features):
    default_val = float(meta["feature_means"][feat])
    min_val = float(meta["feature_min"][feat])
    max_val = float(meta["feature_max"][feat])
    desc = FEATURE_DESCRIPTIONS.get(feat, "")

    with cols[i % 2]:
        if preset == "Rata-rata Data Latih":
            inputs[feat] = default_val
            st.metric(label=f"{feat} ({desc})", value=f"{default_val:.4f}")
        else:
            inputs[feat] = st.number_input(
                label=f"{feat} — {desc}",
                min_value=min_val,
                max_value=max_val,
                value=default_val,
                format="%.4f",
            )

if st.button("Prediksi Harga Rumah", type="primary"):
    X_in = pd.DataFrame([[inputs[f] for f in features]], columns=features)
    pred_val = float(pipeline.predict(X_in)[0])
    est_usd = pred_val * 100_000

    st.subheader("Hasil Prediksi")
    c1, c2 = st.columns(2)
    c1.metric("Median House Value", f"{pred_val:.3f}")
    c2.metric("Estimasi Nilai (USD)", f"${est_usd:,.0f}")