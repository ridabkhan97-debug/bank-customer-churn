
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model.pkl")

st.set_page_config(page_title="Bank Customer Churn Prediction")

st.title("Bank Customer Churn Prediction")
st.write("Enter customer details to predict whether the customer may leave the bank.")

st.subheader("Customer Information")

credit_score = st.number_input("Credit Score", 300, 900, 650)
geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", 18, 100, 35)
tenure = st.number_input("Tenure (Years)", 0, 10, 5)
balance = st.number_input("Account Balance", min_value=0.0, value=50000.0)
products = st.number_input("Number of Products", 1, 4, 1)
credit_card = st.selectbox("Has Credit Card?", [1, 0])
active_member = st.selectbox("Is Active Member?", [1, 0])
salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

if st.button("Predict Customer Churn"):

    input_data = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": credit_card,
        "IsActiveMember": active_member,
        "EstimatedSalary": salary
    }])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("Prediction: Customer may leave the bank.")
    else:
        st.success("Prediction: Customer is likely to stay.")
        
    probability = model.predict_proba(input_data)[0][1]
    st.write(f"Churn Probability: {probability:.2%}")
