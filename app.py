import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- 1. Configuration and Constants ---
# The pipeline was trained on these 29 features first (V1-V28, then Amount).
BASE_FEATURE_COLUMNS = [f'V{i}' for i in range(1, 29)] + ['Amount']
# The final list includes the engineered feature for prediction
FINAL_FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + ['V1_x_V3']

# CRITICAL CHANGE: Lower the threshold to increase Recall (sensitivity to fraud).
# You can adjust this value (e.g., 0.1, 0.2, 0.3) based on testing.
CUSTOM_THRESHOLD = 0.2


# --- 2. Model Loading Function ---
@st.cache_resource
def load_model():
    """Loads the saved pipeline object."""
    try:
        pipeline = joblib.load('deployment_ready_fraud_model.pkl')
        return pipeline
    except FileNotFoundError:
        st.error(
            "Error: Model file 'deployment_ready_fraud_model.pkl' not found. Please place it in the same directory.")
        return None
    except Exception as e:
        st.error(
            f"Error loading model pipeline. Ensure all necessary libraries (sklearn, xgboost, pandas) are installed: {e}")
        return None


fraud_detector = load_model()

# --- 3. Streamlit App Layout ---

if fraud_detector:
    st.title("💳 Real-Time Financial Fraud Prediction")
    st.markdown("---")

    st.header("Simulate a New Transaction")
    st.subheader(f"Key Transaction Inputs (Decision Threshold: {CUSTOM_THRESHOLD})")

    # Input fields for the features we want the user to control (V1, V2, V3, Amount)
    col1, col2 = st.columns(2)
    with col1:
        # Adjusted ranges based on typical dataset min/max for realistic simulation
        v1 = st.slider('V1 (Principal Component 1)', min_value=-30.0, max_value=2.0, value=-1.0)
        v2 = st.slider('V2 (Principal Component 2)', min_value=-10.0, max_value=20.0, value=1.0)
    with col2:
        v3 = st.slider('V3 (Principal Component 3)', min_value=-30.0, max_value=4.0, value=-1.0)
        amount = st.number_input('Transaction Amount', min_value=0.0, max_value=25691.0, value=50.0)

    # Dictionary to hold all 29 base features
    data = {}

    # 4. Populate ALL 29 BASE FEATURES in the CORRECT ORDER
    for col in BASE_FEATURE_COLUMNS:
        # Use user input for the visible features
        if col == 'V1':
            data[col] = v1
        elif col == 'V2':
            data[col] = v2
        elif col == 'V3':
            data[col] = v3
        elif col == 'Amount':
            data[col] = amount
        else:
            # For V4 through V28, use a default value (0.0)
            data[col] = 0.0

    # 5. Create DataFrame and enforce the strict feature order
    input_data = pd.DataFrame([data], columns=BASE_FEATURE_COLUMNS)

    # 6. Add the FINAL engineered feature
    input_data['V1_x_V3'] = input_data['V1'] * input_data['V3']

    st.markdown("---")

    if st.button('Predict Fraud Status', type="primary"):
        # Predict probability using the loaded pipeline
        final_input = input_data[FINAL_FEATURE_COLUMNS]
        prediction_proba = fraud_detector.predict_proba(final_input)[0]

        # 7. Apply the CUSTOM THRESHOLD for decision making
        is_fraudulent = (prediction_proba[1] >= CUSTOM_THRESHOLD)

        st.subheader("Prediction Result")

        if is_fraudulent:
            st.error(f"🚨 **FRAUD DETECTED!**")
            st.markdown(
                f"**Confidence Score (Probability of Fraud):** `{prediction_proba[1] * 100:.2f}%` (Threshold: {CUSTOM_THRESHOLD})")
            st.balloons()
        else:
            st.success(f"✅ **Transaction is LEGITIMATE.**")
            st.markdown(
                f"**Confidence Score (Probability of Fraud):** `{prediction_proba[1] * 100:.2f}%` (Threshold: {CUSTOM_THRESHOLD})")
            st.snow()