import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler

#load trained models, scalar and one hot encoding pickle files
model = tf.keras.models.load_model('Churn_model.h5')
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('one_hot_encoder_geography.pkl', 'rb') as f:
    one_hot_encoder_geography = pickle.load(f)
with open('label_encoder_gender.pkl', 'rb') as f:
    label_encoder_gender = pickle.load(f)

#streamlit app
st.title("Customer Churn Prediction")

#input fields
geography = st.selectbox("Geography", one_hot_encoder_geography.categories_[0])
gender = st.selectbox("Gender", label_encoder_gender.classes_)
age = st.slider("Age", min_value=18, max_value=100)
balance = st.number_input("Balance", min_value=0.0, step=100.0)
credit_score = st.number_input("Credit Score", min_value=0, max_value=850)
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, step=100.0)
tenure = st.slider("Tenure", min_value=0, max_value=30)
num_of_products = st.slider("Number of Products", min_value=1, max_value=4)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])

#create input data dictionary
input_data = {
    "Geography": geography,
    "Gender": label_encoder_gender.transform([gender])[0],
    "Age": age,
    "Balance": balance,
    "CreditScore": credit_score,
    "EstimatedSalary": estimated_salary,
    "Tenure": tenure,
    "NumOfProducts": num_of_products,
    "HasCrCard": has_cr_card,
    "IsActiveMember": is_active_member
}

#encoding and scaling the input data
geography_encoded = one_hot_encoder_geography.transform([[input_data["Geography"]]]).toarray()
geography_encoded_df = pd.DataFrame(geography_encoded, columns=one_hot_encoder_geography.get_feature_names_out(['Geography']))

input_df = pd.DataFrame([input_data])
input_df = pd.concat([input_df.drop("Geography", axis=1), geography_encoded_df], axis=1)
input_df = input_df[scaler.feature_names_in_]
input_df_scaled = scaler.transform(input_df)

#making prediction
prediction = model.predict(input_df_scaled)
prediction_probability = prediction[0][0]

if st.button("Predict Churn"):
    if prediction_probability > 0.5:
        st.write(f"The customer is likely to churn with a probability of {prediction_probability:.2f}.")    
    else:
        st.write(f"The customer is not likely to churn with a probability of {prediction_probability:.2f}.")    