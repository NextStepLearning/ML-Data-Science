import streamlit as st
import pandas as pd

from sklearn.linear_model import LinearRegression

# Dataset

data = {
    "Study_Hours":[1,2,3,4,5],
    "Marks":[30,40,50,60,70]
}

df = pd.DataFrame(data)

X = df[["Study_Hours"]]

y = df["Marks"]

model = LinearRegression()

model.fit(X,y)

# UI

st.title("Student Marks Predictor")

hours = st.number_input("Study Hours")

if st.button("Predict"):
    
    prediction = model.predict([[hours]])
    
    st.write("Predicted Marks:", prediction[0])