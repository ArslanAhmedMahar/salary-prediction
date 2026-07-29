import streamlit as st
from predict import predict_salary, job_title_means

st.set_page_config(page_title="Salary Predictor", page_icon="💰", layout="centered")

st.title("💰 Salary Predictor")
st.write("Enter your details below to get an estimated salary.")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", min_value=18, max_value=70, value=30)
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    education = st.selectbox("Education Level", ["High School", "Bachelor's", "Master's", "PhD"])

with col2:
    job_title = st.selectbox("Job Title", sorted(job_title_means.index))
    experience = st.slider("Years of Experience", min_value=0, max_value=40, value=5)

st.divider()

if st.button("Predict Salary", type="primary"):
    raw_input = {
        "Age": age,
        "Gender": gender,
        "Education Level": education,
        "Job Title": job_title,
        "Years of Experience": experience,
    }
    predicted_salary = predict_salary(raw_input)
    st.metric(label="Estimated Annual Salary", value=f"${predicted_salary:,.2f}")



