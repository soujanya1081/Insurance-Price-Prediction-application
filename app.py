import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler
import os

# Path to model
MODEL_PATH = 'gb_model.pkl'

# Try to load the model (friendly message if not present)
model = None
if os.path.exists(MODEL_PATH):
  try:
    with open(MODEL_PATH, 'rb') as f:
      model = pickle.load(f)
  except Exception as e:
    st.warning(f"Model file found but failed to load: {e}")
else:
  st.warning(f"Model file '{MODEL_PATH}' not found. Please place it in the app directory.")

# Scaler (note: in real deployments you should persist and load the scaler used at training time)
scaler = MinMaxScaler()

# Title
st.title("Insurance Premium Price Prediction App")

# Input widgets
age = st.number_input("Age", min_value=1, max_value=100, value=25)
gender = st.selectbox("Gender", ("Male", "Female"))
bmi = st.number_input("BMI", min_value=10.0, max_value=100.0, value=30.0, format="%.1f")
smoker = st.selectbox("Smoker", ("Yes", "No"))
children = st.number_input("Children", min_value=0, max_value=10, value=0)
region_sel = st.selectbox("Region", ("Southwest", "Southeast", "Northwest", "Northeast"))

# Encoding for categorical variables
smoker_flag = 1 if smoker == "Yes" else 0
region_dict = {"Southwest": 0, "Southeast": 3, "Northwest": 1, "Northeast": 2}
region = region_dict.get(region_sel, 0)
sex_male = 1 if gender == "Male" else 0
sex_female = 1 if gender == "Female" else 0

# Build input dataframe. Column names should match what the model expects.
input_features = pd.DataFrame({
  'age': [age],
  'bmi': [bmi],
  'children': [children],
  'region': [region],
  'smoker': [smoker_flag],
  'sex_female': [sex_female],
  'sex_male': [sex_male]
})

# Apply min-max scaling to numeric columns (this fits on the single sample).
# If you have the scaler used during training, load and use that instead.
try:
  input_features[['age', 'bmi']] = scaler.fit_transform(input_features[['age', 'bmi']])
except Exception:
  # if something goes wrong with scaling, continue without crashing
  pass

# Prediction button
if st.button('Predict'):
  if model is None:
    st.error(f"Model not loaded. Please place '{MODEL_PATH}' in this folder and restart the app.")
  else:
    try:
      prediction = model.predict(input_features)
      # If the model predicts log(charges), convert with exp(); otherwise adjust as needed.
      output = round(float(np.exp(prediction[0])), 2)
      st.success(f"Predicted Charges: ${output}")
    except Exception as e:
      st.error(f"Prediction failed: {e}")