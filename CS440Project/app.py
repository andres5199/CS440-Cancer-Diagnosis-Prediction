import streamlit as st
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="Breast Cancer Risk Assessment",
    page_icon="🔬",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Space+Mono:wght@400;700&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #0a0a0f 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    h1, h2, h3 {
        font-family: 'DM Sans', sans-serif !important;
        color: #f0f0f0 !important;
    }
    
    .main-title {
        font-family: 'DM Sans', sans-serif;
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d4ff, #7b2cbf, #ff6b6b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        font-family: 'Space Mono', monospace;
        color: #8892b0;
        text-align: center;
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }
    
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 1.5rem;
        margin: 1rem 0;
    }
    
    .stNumberInput label {
        font-family: 'DM Sans', sans-serif !important;
        color: #ccd6f6 !important;
        font-weight: 500 !important;
    }
    
    .result-benign {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(6, 78, 59, 0.2) 100%);
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }
    
    .result-malignant {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(127, 29, 29, 0.2) 100%);
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }
    
    .diagnosis-text {
        font-family: 'DM Sans', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    
    .confidence-text {
        font-family: 'Space Mono', monospace;
        font-size: 1.1rem;
        color: #8892b0;
    }
    
    .probability-value {
        font-family: 'Space Mono', monospace;
        font-size: 3rem;
        font-weight: 700;
    }
    
    .stProgress > div > div {
        background: linear-gradient(90deg, #10b981, #059669);
    }
    
    .css-1d391kg, [data-testid="stSidebar"] {
        background: rgba(10, 10, 15, 0.95);
    }
    
    .info-box {
        background: rgba(0, 212, 255, 0.08);
        border-left: 3px solid #00d4ff;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: rgba(251, 191, 36, 0.08);
        border-left: 3px solid #fbbf24;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    
    .feature-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    .stButton > button {
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 600 !important;
        background: linear-gradient(135deg, #7b2cbf 0%, #00d4ff 100%) !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 40px rgba(123, 44, 191, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'bayesian_model.joblib')
    scaler_path = os.path.join(os.path.dirname(__file__), 'scaler.joblib')
    metadata_path = os.path.join(os.path.dirname(__file__), 'model_metadata.joblib')
    
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        metadata = joblib.load(metadata_path)
        return model, scaler, metadata
    except FileNotFoundError:
        return None, None, None

model, scaler, metadata = load_model()

st.markdown('<h1 class="main-title">🔬 Breast Cancer Risk Assessment</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Bayesian Network Classification System</p>', unsafe_allow_html=True)

if model is None:
    st.error("Model not found! Please run `python train_model.py` first.")
    st.stop()

st.markdown("### 📊 Enter Diagnostic Measurements")
st.markdown('<p style="color: #8892b0; font-size: 0.9rem;">Input values from Fine Needle Aspirate (FNA) analysis</p>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    radius = st.number_input(
        "Mean Radius",
        min_value=5.0,
        max_value=30.0,
        value=14.0,
        step=0.1,
        help="Mean distance from center to points on the perimeter (typical range: 6-28)"
    )

with col2:
    texture = st.number_input(
        "Mean Texture",
        min_value=5.0,
        max_value=40.0,
        value=19.0,
        step=0.1,
        help="Standard deviation of gray-scale values (typical range: 9-40)"
    )

with col3:
    perimeter = st.number_input(
        "Mean Perimeter",
        min_value=40.0,
        max_value=200.0,
        value=92.0,
        step=0.1,
        help="Mean perimeter measurement in pixels (typical range: 43-189)"
    )

st.markdown("---")

col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    predict_clicked = st.button("🔍 Analyze Sample", type="primary", use_container_width=True)

if predict_clicked:
    input_data = np.array([[radius, texture, perimeter]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]
    
    benign_prob = probabilities[0] * 100
    malignant_prob = probabilities[1] * 100
    
    st.markdown("---")
    st.markdown("### 🎯 Classification Result")
    
    if prediction == 0:
        st.markdown(f"""
        <div class="result-benign">
            <p class="confidence-text">CLASSIFICATION</p>
            <p class="diagnosis-text" style="color: #10b981;">✓ BENIGN</p>
            <p class="probability-value" style="color: #10b981;">{benign_prob:.1f}%</p>
            <p class="confidence-text">confidence score</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-malignant">
            <p class="confidence-text">CLASSIFICATION</p>
            <p class="diagnosis-text" style="color: #ef4444;">⚠ MALIGNANT</p>
            <p class="probability-value" style="color: #ef4444;">{malignant_prob:.1f}%</p>
            <p class="confidence-text">confidence score</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 📈 Probability Breakdown")
    
    col_prob1, col_prob2 = st.columns(2)
    
    with col_prob1:
        st.markdown(f"""
        <div class="feature-card">
            <p style="color: #8892b0; margin: 0; font-size: 0.85rem;">Benign Probability</p>
            <p style="color: #10b981; font-size: 1.5rem; font-weight: 700; margin: 0.5rem 0;">{benign_prob:.2f}%</p>
        </div>
        """, unsafe_allow_html=True)
        st.progress(benign_prob / 100)
    
    with col_prob2:
        st.markdown(f"""
        <div class="feature-card">
            <p style="color: #8892b0; margin: 0; font-size: 0.85rem;">Malignant Probability</p>
            <p style="color: #ef4444; font-size: 1.5rem; font-weight: 700; margin: 0.5rem 0;">{malignant_prob:.2f}%</p>
        </div>
        """, unsafe_allow_html=True)
        st.progress(malignant_prob / 100)
    
    st.markdown("### 📋 Input Summary")
    
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        st.markdown(f"""
        <div class="feature-card">
            <p style="color: #8892b0; margin: 0; font-size: 0.8rem;">Mean Radius</p>
            <p style="color: #00d4ff; font-size: 1.3rem; font-weight: 600; margin: 0;">{radius}</p>
        </div>
        """, unsafe_allow_html=True)
    with col_s2:
        st.markdown(f"""
        <div class="feature-card">
            <p style="color: #8892b0; margin: 0; font-size: 0.8rem;">Mean Texture</p>
            <p style="color: #00d4ff; font-size: 1.3rem; font-weight: 600; margin: 0;">{texture}</p>
        </div>
        """, unsafe_allow_html=True)
    with col_s3:
        st.markdown(f"""
        <div class="feature-card">
            <p style="color: #8892b0; margin: 0; font-size: 0.8rem;">Mean Perimeter</p>
            <p style="color: #00d4ff; font-size: 1.3rem; font-weight: 600; margin: 0;">{perimeter}</p>
        </div>
        """, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧬 About This Tool")
    st.markdown("""
    <div class="info-box">
    This tool uses a <strong>Gaussian Naive Bayes</strong> classifier trained on the Wisconsin Diagnostic Breast Cancer dataset.
    </div>
    """, unsafe_allow_html=True)
    
    if metadata:
        st.markdown("### 📊 Model Statistics")
        st.markdown(f"""
        | Metric | Value |
        |--------|-------|
        | Accuracy | {metadata['accuracy']:.1%} |
        | Precision | {metadata['precision']:.1%} |
        | Recall | {metadata['recall']:.1%} |
        | ROC-AUC | {metadata['auc']:.1%} |
        """)
        
        st.markdown("### 📁 Training Data")
        st.markdown(f"""
        - **Total Samples:** {metadata['n_samples']}
        - **Benign:** {metadata['n_benign']}
        - **Malignant:** {metadata['n_malignant']}
        """)
    
    st.markdown("### 📐 Feature Guide")
    st.markdown("""
    **Mean Radius**: Average distance from the center to perimeter points of cell nuclei.
    
    **Mean Texture**: Standard deviation of gray-scale intensity values.
    
    **Mean Perimeter**: Average perimeter of cell nuclei boundaries.
    """)
    
    st.markdown("""
    <div class="warning-box">
    <strong>⚠️ Medical Disclaimer</strong><br>
    This tool is for <em>educational purposes only</em>. Always consult a qualified healthcare provider.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("""
    <p style="color: #64748b; font-size: 0.8rem; text-align: center;">
    Built with Streamlit • CS440 Project
    </p>
    """, unsafe_allow_html=True)
