import streamlit as st
import pandas as pd
import joblib


model = joblib.load("model.pkl")
model_features = joblib.load("model_features.pkl")
scaler = joblib.load("scaler.pkl")

st.title("🚚 Food Delivery Time Prediction")


distance = st.number_input("Distance (km)", min_value=0.0)
prep_time = st.number_input("Preparation Time (min)", min_value=0)
experience = st.number_input("Courier Experience (yrs)", min_value=0)

weather = st.selectbox("Weather", ["Clear", "Rainy", "Foggy", "Windy"])
traffic = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
time_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])
vehicle = st.selectbox("Vehicle Type", ["Bike", "Scooter"])


input_data = pd.DataFrame([{
    "Distance_km": distance,
    "Preparation_Time_min": prep_time,
    "Courier_Experience_yrs": experience,
    "Weather": weather,
    "Traffic_Level": traffic,
    "Time_of_Day": time_day,
    "Vehicle_Type": vehicle
}])

# Feature engineering
input_data['Distance_per_min'] = input_data['Distance_km'] / (input_data['Preparation_Time_min'] + 1)
input_data['Exp_Distance'] = input_data['Courier_Experience_yrs'] * input_data['Distance_km']

# Encoding
input_data = pd.get_dummies(input_data)
input_data = input_data.reindex(columns=model_features, fill_value=0)

# Scaling
input_data = scaler.transform(input_data)


predict_clicked = st.button("Predict Delivery Time", key="predict_btn")

if predict_clicked:
    prediction = model.predict(input_data)

    st.success(f"Estimated Delivery Time: {prediction[0]:.2f} minutes")

    # Input summary
    st.subheader("📈 Input Summary")

    input_display = pd.DataFrame({
        "Feature": ["Distance", "Prep Time", "Experience"],
        "Value": [distance, prep_time, experience]
    })

    st.bar_chart(input_display.set_index("Feature"))

    # Feature importance
    st.subheader("📊 Feature Importance")

    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        'Feature': model_features,
        'Importance': importance
    }).sort_values(by="Importance", ascending=False)

    st.bar_chart(importance_df.set_index("Feature"))