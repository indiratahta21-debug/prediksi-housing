import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Harga Rumah",
    page_icon="🏠",
    layout="centered",
)

MODEL_PATH = "model_housing_pipeline.pkl"
RENTANG_LATIH = {
    "lotsize": (1650, 16200),
    "bedrooms": (1, 6),
    "bathrms": (1, 4),
    "stories": (1, 4),
}

@st.cache_resource
def muat_model(path: str):
    return joblib.load(path)

try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"File model '{MODEL_PATH}' tidak ditemukan di repository.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

st.title("🏠 Prediksi Harga Rumah (Housing.csv)")
st.write("Masukkan 5 atribut rumah untuk memperoleh estimasi harga.")

with st.expander("Informasi Model & Evaluasi"):
    st.write("- **Algoritma:** Linear Regression + Pipeline (`StandardScaler`, `OneHotEncoder`)")
    st.write("- **Dataset:** Housing.csv (546 baris, target `price`)")
    st.write("- **Metrik Uji (split 80/20):** MAE 12.301,14 | RMSE 17.200,79 | R² 0,5571")

lotsize = st.number_input("Luas Tanah (lotsize)", min_value=500, max_value=30000, value=4600, step=100)
bedrooms = st.number_input("Jumlah Kamar Tidur (bedrooms)", min_value=0, max_value=10, value=3, step=1)
bathrms = st.number_input("Jumlah Kamar Mandi (bathrms)", min_value=0, max_value=6, value=1, step=1)
stories = st.number_input("Jumlah Lantai (stories)", min_value=0, max_value=6, value=2, step=1)
airco = st.selectbox("AC / Air Conditioning (airco)", options=["no", "yes"])

if st.button("Prediksi Harga"):
    if bedrooms == 0 or bathrms == 0 or stories == 0:
        st.error("Jumlah kamar tidur, kamar mandi, dan lantai tidak boleh 0.")
    else:
        nilai = {
            "lotsize": lotsize,
            "bedrooms": bedrooms,
            "bathrms": bathrms,
            "stories": stories,
            "airco": airco,
        }
        luar = [
            f"{k} ({lo}-{hi})"
            for k, (lo, hi) in RENTANG_LATIH.items()
            if not (lo <= nilai[k] <= hi)
        ]
        if luar:
            st.warning("Input di luar rentang data latih: " + ", ".join(luar) + ". Prediksi kurang reliable.")

        try:
            df_input = pd.DataFrame([nilai])
            prediksi = float(model.predict(df_input)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            prediksi_aman = max(prediksi, 0.0)
            st.subheader("Hasil Prediksi")
            st.metric("Estimasi Harga", f"${prediksi_aman:,.2f}")
            st.bar_chart(pd.DataFrame({"Nilai": [lotsize]}, index=["lotsize"]))