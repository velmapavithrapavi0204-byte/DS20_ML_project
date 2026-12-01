# Libraries 
import joblib # To use the model and scaler
import pandas as pd  # Receive user input in dataframe format
import streamlit as st # To build the frontend 
from pathlib import Path  # Help to access the files in a folder

# BASE = ML-Project
BASE = Path(__file__).parent # To get the path of parent folder

# Download the model using joblib
model = joblib.load(BASE/"artifacts"/"model.joblib")

# Download the scaler_data = scaler & cols_to_scale
scaler_data = joblib.load(BASE/"artifacts"/"scaler.joblib")

scaler = scaler_data["scaler"]
scale_cols = scaler_data["cols_to_scale"]



# Converting Categorical into Numerical values 

categories = {
    "Insurance_Plan" : { "Bronze":0, "Silver" : 1, "Gold":2},
    "Region" : {'Northwest':1, 'Southeast':2, 'Northeast':0, 'Southwest':3},
    "BMI_Category" :{'Normal':0, 'Obesity':1, 'Overweight':2, 'Underweight':3},
    "Medical History" : {'Diabetes' :6,
             'High blood pressure' : 6,
             'Heart disease':8,
             'Thyroid':5,
             'No Disease':0,
             'Diabetes & High blood pressure' :12,
             'High blood pressure & Heart disease':14,
             'Diabetes & Heart disease':14,
             'Diabetes & Thyroid':11
             },
    "Gender" :{"Female":0,"Male":1},
    "Smoking_Status" : {'No Smoking' :(0,0), 'Regular' :(0,1), 'Occasional' :(1,0)},
    "Employment_Status" :{'Salaried':(1,0), 'Self-Employed' :(0,1), 'Freelancer':(0,0)}

}

# Input -> convert category to numeric -> scale the values -> Predict the output

st.title("Premium Prediction For Life Insurance")
# Receive the user data in a form
with st.form("input"):
    age = st.number_input("Age", min_value =18,max_value =100, value=20)
    region = st.selectbox("Region", categories["Region"])
    dependants = st.number_input("Number Of Dependants",min_value =0 ,max_value = 5, value =0)
    bmi = st.selectbox("BMI Category", categories["BMI_Category"])
    income = st.number_input("Income ",min_value= 0, max_value =100, value = 10)
    history = st.selectbox("Medical History", categories["Medical History"])
    plan = st.selectbox("Insurance Plan", categories["Insurance_Plan"])
    gender = st.selectbox("Gender", categories["Gender"])
    smoking = st.selectbox("Smoking Status", categories["Smoking_Status"])
    employment = st.selectbox("Employment Status", categories ["Employment_Status"])
    submitted = st.form_submit_button("Submit the details")

# Convert the user input into a dataframe format such a way that your ML model understand it
if submitted:
    data_df = pd.DataFrame([{
        "Age": age,
        "Region": categories["Region"].get(region),
        "Number Of Dependants": dependants,
        "BMI_Category": categories["BMI_Category"].get(bmi),
        "Income_Lakhs": income,
        "Medical History": categories["Medical History"].get(history),
        "Insurance_Plan": categories["Insurance_Plan"].get(plan),
        "Gender_Male": categories["Gender"].get(gender),
        "Smoking_Status_Occasional": categories["Smoking_Status"].get(smoking)[0],
        "Smoking_Status_Regular": categories["Smoking_Status"].get(smoking)[1],
        "Employment_Status_Salaried": categories["Employment_Status"].get(employment)[0],
        "Employment_Status_Self-Employed": categories["Employment_Status"].get(employment)[1],
        

    }])

    data_df[scale_cols] = scaler.transform(data_df[scale_cols])
    predicted_premium = model.predict(data_df)
    st.success(f"Premium Need to Pay : {predicted_premium}")
