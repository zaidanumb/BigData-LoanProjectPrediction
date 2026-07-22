import pandas as pd
import numpy as np
import joblib
import streamlit as st

# Page config
st.set_page_config(page_title="Prediksi Risiko Pinjaman", page_icon="🏦", layout="wide")

# Load model and artifacts
@st.cache_resource
def load_model():
    model = joblib.load('models/xgboost_loan_default_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    selected_features = joblib.load('models/selected_features.pkl')
    return model, scaler, selected_features

model, scaler, selected_features = load_model()

# Header
st.title("🏦 Prediksi Risiko Pinjaman")
st.markdown("---")
st.info(f"Menggunakan {len(selected_features)} fitur terpilih untuk prediksi")

# Calculate default values for input fields
# Load the original data to get median values
df = pd.read_csv('Loan_default.csv')
df = df.drop(columns=['LoanID'])

# Encode categorical variables
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
cat_cols = df.select_dtypes(include='object').columns.tolist()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

default_values = df[selected_features].median()

# Create two columns: left for input, right for output
input_col, output_col = st.columns([1, 1])

# Input form (left column)
with input_col:
    st.subheader("Informasi Peminjam")
    
    age = st.number_input("Age (Usia)", value=int(default_values['Age']), min_value=18, max_value=69, step=1)
    income = st.number_input("Income (Pendapatan) - USD", value=float(default_values['Income']), min_value=0.0, step=1000.0)
    interest_rate = st.number_input("Interest Rate (Bunga %)", value=float(default_values['InterestRate']), min_value=0.0, max_value=25.0, step=0.1)
    months_employed = st.number_input("Months Employed (Bulan Bekerja)", value=int(default_values['MonthsEmployed']), min_value=0, max_value=119, step=1)
    loan_amount = st.number_input("Loan Amount (Jumlah Pinjaman) - USD", value=float(default_values['LoanAmount']), min_value=0.0, step=1000.0)
    has_cosigner = st.selectbox("Has CoSigner (Ada Penjamin)", ['Yes', 'No'], index=0 if default_values['HasCoSigner'] > 0.5 else 1)
    has_dependents = st.selectbox("Has Dependents (Ada Tanggungan)", ['Yes', 'No'], index=0 if default_values['HasDependents'] > 0.5 else 1)
    employment_type = st.selectbox("Employment Type (Tipe Pekerjaan)", ['Full-time', 'Unemployed'], index=0 if default_values['EmploymentType'] < 0.5 else 1)
    
    # Predict button
    st.markdown("---")
    predict_btn = st.button("Prediksi Risiko", type="primary", use_container_width=True)

# Output column (right column)
with output_col:
    st.subheader("Hasil Prediksi")
    
    # Placeholder for results
    result_placeholder = st.empty()
    
    if predict_btn:
        # Create input data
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
        
        # Create DataFrame with correct column order
        input_df = pd.DataFrame([input_data])
        input_df = input_df[selected_features]
        
        # Scale and predict
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0, 1]
        
        # Determine risk level
        risk_level = 'TINGGI' if probability > 0.6 else 'SEDANG' if probability > 0.3 else 'RENDAH'
        
        # Display result in the placeholder
        with result_placeholder.container():
            if prediction == 1:
                st.error(f"🚨 PREDIKSI: RISIKO TINGGI - KEMUNGKINAN GAGAL BAYAR")
            else:
                st.success(f"✅ PREDIKSI: RISIKO RENDAH - KEMUNGKINAN MAMPU BAYAR")
            
            # Probability
            st.metric("Probabilitas Gagal Bayar", f"{probability:.2%}")
            
            # Risk level
            if risk_level == 'TINGGI':
                st.warning(f"Tingkat Risiko: {risk_level}")
            elif risk_level == 'SEDANG':
                st.info(f"Tingkat Risiko: {risk_level}")
            else:
                st.success(f"Tingkat Risiko: {risk_level}")
            
            # Status
            st.markdown(f"**Status:** {'TIDAK MAMPU BAYAR (1)' if prediction == 1 else 'MAMPU BAYAR (0)'}")
            
            # Recommendation
            st.markdown("---")
            st.subheader("Rekomendasi")
            if probability > 0.6:
                st.error("🛑 TOLAK: Risiko gagal bayar tinggi.")
                st.error("Pertimbangkan opsi lain.")
            elif probability > 0.3:
                st.warning("⚠️ HATI-HATI: Risiko sedang.")
                st.warning("Mungkin perlu jaminan tambahan atau bunga lebih tinggi.")
            else:
                st.success("✅ SETUJU: Risiko rendah.")
                st.success("Pinjaman dapat disetujui dengan syarat standar.")
    else:
        with result_placeholder.container():
            st.info("👈 Masukkan informasi peminjam dan klik 'Prediksi Risiko' untuk melihat hasil")

# Footer
st.markdown("---")
st.markdown("💡 *Catatan: Default = Gagal Bayar (Tidak mampu mengembalikan pinjaman)*")
