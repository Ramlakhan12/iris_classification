import streamlit as st
import numpy as np
import joblib
import os

# Load saved model and target names
model = joblib.load('iris_model.pkl')
target_names = joblib.load('target_names.pkl')

st.title("🌸 Iris Flower Predictor (using saved model)")

st.write("Enter the flower's features to predict its species:")

# Input fields
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.0)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2)

# Predict button
if st.button("Predict"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]
    predicted_class = target_names[prediction]
    
    st.success(f"🌺 Predicted Iris Species: **{predicted_class.capitalize()}**")

    # Display image
    image_path = f"images/{predicted_class.lower()}.png"  # Assumes image names like setosa.jpg, versicolor.jpg, virginica.jpg
    
    if os.path.exists(image_path):
        st.image(
        image_path,
        caption=f"Iris {predicted_class.capitalize()}",
        width=300  # adjust this value as needed
    )
    else:
        st.warning("No image available for this species.")
