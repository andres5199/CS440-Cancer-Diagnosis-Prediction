import streamlit as st
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Risk Checker",
    page_icon="🏥",
    layout="centered"
)

# Title and description
st.title("🏥 Breast Cancer Risk Checker")
st.write("Enter the diagnostic test values below to estimate the probability of a malignant tumor.")

# Input section
st.subheader("📊 Input Features (from diagnostic test)")

# Create columns for better layout
col1, col2, col3 = st.columns(3)

with col1:
    radius = st.number_input(
        "Mean Radius", 
        min_value=0.0, 
        value=17.0,
        step=0.1,
        help="Mean of distances from center to points on the perimeter"
    )

with col2:
    texture = st.number_input(
        "Mean Texture", 
        min_value=0.0, 
        value=10.38,
        step=0.1,
        help="Standard deviation of gray-scale values"
    )

with col3:
    perimeter = st.number_input(
        "Mean Perimeter", 
        min_value=0.0, 
        value=122.8,
        step=0.1,
        help="Mean perimeter measurement"
    )

# Predict button
st.write("")  # Spacing
if st.button("🔍 Predict", type="primary", use_container_width=True):
    # Placeholder for prediction - will add model later
    st.success("✅ Prediction feature will be added here!")
    st.info("Model loading will be implemented next.")
    
    # This is where the model prediction will go
    # For now, just show the input values
    st.write("**Input values:**")
    st.write(f"- Radius: {radius}")
    st.write(f"- Texture: {texture}")
    st.write(f"- Perimeter: {perimeter}")

# Sidebar with information
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This tool uses a neural network model trained on the 
    Wisconsin Breast Cancer Diagnostic dataset to predict 
    the probability of a malignant tumor based on diagnostic 
    test measurements.
    """)
    
    st.header("📋 Instructions")
    st.write("""
    1. Enter the three diagnostic values
    2. Click the Predict button
    3. View the probability and diagnosis
    """)
    
    st.header("⚠️ Disclaimer")
    st.write("""
    This is for educational purposes only. 
    Always consult with a medical professional 
    for actual medical diagnoses.
    """)