"""Customer Churn Prediction — Streamlit App"""

import pickle
import streamlit as st
import pandas as pd


st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

@st.cache_resource
def load_model():
    """loads best random forest model"""

    with open("models/best_tuned_RandomForestClassifier.pkl", "rb") as file:
        model = pickle.load(file)
    return model


model = load_model()

# App Title
st.title("Customer Churn Prediction")
st.markdown(
    """
    Predict whether a bank customer is likely to leave the bank.
    Enter the customer's information below to generate a prediction.
    """
)

st.divider()

# Customer Input
st.subheader("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=18, max_value=100, value=35)

with col2:
    tenure = st.number_input("Tenure (Years)", min_value=0, max_value=10, value=5)
    balance = st.number_input("Account Balance", min_value=0.0, value=10000.0, step=1000.0)
    num_products = st.selectbox("Number of Products", [1, 2, 3, 4])

with col3:
    has_cr_card = st.selectbox("Has Credit Card", ["Yes", "No"])
    is_active_member = st.selectbox("Active Member", ["Yes", "No"])
    estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0, step=1000.0)

st.divider()

# Prediction Button
if st.button("Predict Churn", type="primary", use_container_width=True):

    # Convert categorical features
    female = 1 if gender == "Female" else 0
    germany = 1 if geography == "Germany" else 0
    spain = 1 if geography == "Spain" else 0

    has_cr_card = 1 if has_cr_card == "Yes" else 0
    is_active_member = 1 if is_active_member == "Yes" else 0

    # Create input features
    input_data = pd.DataFrame(
        [[credit_score, age, tenure, balance, num_products, has_cr_card,
          is_active_member, estimated_salary, female, germany, spain]],
        columns=["CreditScore","Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
                 "EstimatedSalary", "Female", "Germany", "Spain"])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("Prediction Results")
    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("⚠️ Customer is likely to churn")
        else:
            st.success("✅ Customer is likely to stay")

    with col2:
        st.metric(label="Churn Probability", value=f"{probability:.2%}")

    if probability < 0.30:
        risk = "Low Risk"
        st.success(f"Customer Churn Risk: {risk}")

    elif probability < 0.60:
        risk = "Medium Risk"
        st.warning(f"Customer Churn Risk: {risk}")

    else:
        risk = "High Risk"
        st.error(f"Customer Churn Risk: {risk}")

    # Probability Visualization
    st.subheader("Churn Probability")

    probability_df = pd.DataFrame(
        {
            "Category": ["Stay", "Churn"],
            "Probability": [
                1 - probability,
                probability
            ]
        }
    )

    st.bar_chart(
        probability_df.set_index("Category")
    )

    # Customer Summary
    st.subheader("Customer Summary")

    summary = pd.DataFrame({
        "Feature": [
            "Credit Score",
            "Geography",
            "Gender",
            "Age",
            "Tenure",
            "Balance",
            "Number of Products",
            "Credit Card",
            "Active Member",
            "Estimated Salary"
        ],
        "Value": [
            credit_score,
            geography,
            gender,
            age,
            tenure,
            balance,
            num_products,
            has_cr_card,
            is_active_member,
            estimated_salary
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )
