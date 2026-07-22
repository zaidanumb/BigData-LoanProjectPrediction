import pandas as pd
import numpy as np
import joblib
import streamlit as st

# Page config
st.set_page_config(page_title="Prediksi Risiko Pinjaman", page_icon="🏦", layout="wide")

# Custom CSS to reduce spacing
st.markdown("""
<style>
    .stApp {
        padding-top: 1rem;
    }
    .stTitle {
        font-size: 1.5rem;
    }
    div[data-testid="stVerticalBlock"] > div {
        padding: 0.25rem 0;
    }
    .metric-container {
        padding: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Load model and artifacts
@st.cache_resource
def load_model():
    model = joblib.load('models/xgboost_loan_default_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    selected_features = joblib.load('models/selected_features.pkl')
    return model, scaler, selected_features

model, scaler, selected_features = load_model()

# Header (compact)
st.markdown("### 🏦 Prediksi Risiko Pinjaman")
st.caption(f"Menggunakan {len(selected_features)} fitur terpilih untuk prediksi")

# Calculate default values for input fields
df = pd.read_csv('Loan_default.csv')
df = df.drop(columns=['LoanID'])

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
cat_cols = df.select_dtypes(include='object').columns.tolist()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

default_values = df[selected_features].median()

# Create two columns: left for input, right for output
input_col, output_col = st.columns([1, 1])

# Input form (left column) - compact
with input_col:
    st.markdown("#### Informasi Peminjam")
    
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Usia", value=int(default_values['Age']), min_value=18, max_value=69, step=1, label_visibility="collapsed")
        st.caption("Age (18-69)")
    with col2:
        income = st.number_input("Pendapatan", value=float(default_values['Income']), min_value=0.0, step=1000.0, label_visibility="collapsed")
        st.caption("Income (USD)")
    
    col3, col4 = st.columns(2)
    with col3:
        interest_rate = st.number_input("Bunga", value=float(default_values['InterestRate']), min_value=0.0, max_value=25.0, step=0.1, label_visibility="collapsed")
        st.caption("Interest Rate (%)")
    with col4:
        months_employed = st.number_input("Bulan Kerja", value=int(default_values['MonthsEmployed']), min_value=0, max_value=119, step=1, label_visibility="collapsed")
        st.caption("Months Employed")
    
    col5, col6 = st.columns(2)
    with col5:
        loan_amount = st.number_input("Jumlah Pinjaman", value=float(default_values['LoanAmount']), min_value=0.0, step=1000.0, label_visibility="collapsed")
        st.caption("Loan Amount (USD)")
    with col6:
        has_cosigner = st.selectbox("Penjamin", ['Yes', 'No'], index=0 if default_values['HasCoSigner'] > 0.5 else 1, label_visibility="collapsed")
        st.caption("Has CoSigner")
    
    col7, col8 = st.columns(2)
    with col7:
        has_dependents = st.selectbox("Tanggungan", ['Yes', 'No'], index=0 if default_values['HasDependents'] > 0.5 else 1, label_visibility="collapsed")
        st.caption("Has Dependents")
    with col8:
        employment_type = st.selectbox("Tipe Pekerjaan", ['Full-time', 'Unemployed'], index=0 if default_values['EmploymentType'] < 0.5 else 1, label_visibility="collapsed")
        st.caption("Employment Type")
    
    predict_btn = st.button("Prediksi Risiko", type="primary", use_container_width=True)

# Output column (right column) - compact
with output_col:
    st.markdown("#### Hasil Prediksi")
    result_placeholder = st.empty()
    
    if predict_btn:
        input_data = {
            'Age': age,
            'InterestRate': interest_rate,
            'Income': income,
            'HasCoSigner': 1 if has_cosigner == 'Yes' else 0,
            'HasDependents': 1 if has_dependents == 'Yes' else 0,
            'MonthsEmployed': months_employed,
            'LoanAmount': loan_amount,
            'EmploymentType': 0 if employment_type == 'Full-time' else 1
        }
        
        input_df = pd.DataFrame([input_data])
        input_df = input_df[selected_features]
        
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0, 1]
        
        risk_level = 'TINGGI' if probability > 0.6 else 'SEDANG' if probability > 0.3 else 'RENDAH'
        
        with result_placeholder.container():
            if prediction == 1:
                st.error(f"🚨 RISIKO TINGGI - GAGAL BAYAR")
            else:
                st.success(f"✅ RISIKO RENDAH - MAMPU BAYAR")
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Probabilitas", f"{probability:.2%}")
            with col_b:
                if risk_level == 'TINGGI':
                    st.warning(risk_level)
                elif risk_level == 'SEDANG':
                    st.info(risk_level)
                else:
                    st.success(risk_level)
            
            st.markdown(f"**Status:** {'TIDAK MAMPU BAYAR (1)' if prediction == 1 else 'MAMPU BAYAR (0)'}")
            
            st.markdown("**Rekomendasi:**")
            if probability > 0.6:
                st.error("🛑 TOLAK: Risiko gagal bayar tinggi. Pertimbangkan opsi lain.")
            elif probability > 0.3:
                st.warning("⚠️ HATI-HATI: Risiko sedang. Perlu jaminan tambahan atau bunga lebih tinggi.")
            else:
                st.success("✅ SETUJU: Risiko rendah. Pinjaman dapat disetujui dengan syarat standar.")
    else:
        with result_placeholder.container():
            st.info("👈 Masukkan informasi dan klik 'Prediksi Risiko'")

st.caption("💡 Default = Gagal Bayar (Tidak mampu mengembalikan pinjaman)")
