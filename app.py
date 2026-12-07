
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

st.title("🚢 Titanic Survival Prediction")
st.write("Enter the passenger details to predict survival.")

@st.cache_resource
def load_model():
    return joblib.load("titanic_model.pkl")

try:
    model = load_model()

    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Sex", ["female", "male"])
    age = st.slider("Age", 1, 80, 25)
    sibsp = st.number_input("Siblings/Spouses Aboard", 0, 8, 0)
    parch = st.number_input("Parents/Children Aboard", 0, 6, 0)
    fare = st.number_input("Ticket Fare", min_value=0.0, value=32.0)
    embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

    if st.button("Predict Survival"):
        passenger = pd.DataFrame([{
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Embarked": embarked
        }])

        prediction = model.predict(passenger)[0]

        if prediction == 1:
            st.success("Prediction: Likely to survive")
        else:
            st.error("Prediction: Unlikely to survive")

        st.caption("This is a machine-learning estimate, not a certainty.")

except FileNotFoundError:
    st.warning("Model file not found. Please add titanic_model.pkl to this repository.")
