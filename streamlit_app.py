import os

import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SuperKart Sales Predictor", page_icon="🛒", layout="centered")

# Backend URL is read from the environment so the same image works everywhere:
# - under docker compose, it defaults to the backend service on the shared network
# - standalone, set BACKEND_URL to the backend's public forwarded URL (no trailing slash)
BACKEND_URL = os.environ.get("BACKEND_URL", "http://backend:7860")

st.title("SuperKart Sales Forecast")
st.write("Predict a product's expected sales revenue at a given store.")

tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        product_weight = st.number_input("Product Weight", min_value=0.0, value=12.66)
        product_sugar_content = st.selectbox("Product Sugar Content", ["Low Sugar", "Regular", "No Sugar"])
        product_allocated_area = st.number_input("Product Allocated Area", min_value=0.0, max_value=1.0, value=0.03, step=0.001, format="%.3f")
        product_mrp = st.number_input("Product MRP", min_value=0.0, value=117.08)
        product_id_char = st.selectbox("Product Id Prefix", ["FD", "DR", "NC"])
    with col2:
        store_size = st.selectbox("Store Size", ["Small", "Medium", "High"])
        store_location = st.selectbox("Store Location City Type", ["Tier 1", "Tier 2", "Tier 3"])
        store_type = st.selectbox("Store Type", ["Food Mart", "Supermarket Type1", "Supermarket Type2", "Departmental Store"])
        store_age = st.number_input("Store Age (Years)", min_value=0, value=16)
        product_category = st.selectbox("Product Type Category", ["Perishables", "Non Perishables"])

    if st.button("Predict Sales"):
        payload = {
            "Product_Weight": product_weight,
            "Product_Sugar_Content": product_sugar_content,
            "Product_Allocated_Area": product_allocated_area,
            "Product_MRP": product_mrp,
            "Store_Size": store_size,
            "Store_Location_City_Type": store_location,
            "Store_Type": store_type,
            "Product_Id_char": product_id_char,
            "Store_Age_Years": store_age,
            "Product_Type_Category": product_category,
        }
        try:
            response = requests.post(f"{BACKEND_URL}/v1/predict", json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            st.success(f"Predicted Sales: {result['predicted_sales']}")
        except Exception as e:
            st.error(f"Request failed: {e}")

with tab2:
    uploaded_file = st.file_uploader("Upload a CSV file with the required feature columns", type="csv")
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.dataframe(batch_df.head())
        if st.button("Run Batch Prediction"):
            files = {"file": batch_df.to_csv(header=True, index=False).encode("utf-8")}
            try:
                response = requests.post(f"{BACKEND_URL}/v1/predictbatch", files=files, timeout=60)
                response.raise_for_status()
                predictions = response.json()
                batch_df["Predicted_Sales"] = [predictions[str(i)] for i in range(len(batch_df))]
                st.dataframe(batch_df)
                st.download_button(
                    "Download Predictions",
                    batch_df.to_csv(index=False).encode("utf-8"),
                    "superkart_predictions.csv",
                    "text/csv",
                )
            except Exception as e:
                st.error(f"Request failed: {e}")
