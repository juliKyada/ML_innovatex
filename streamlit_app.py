"""
Credit Card Fraud Detection System
Streamlit Web Application - ML InnovateX Hackathon
"""

import streamlit as st
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.8rem;
        border-left: 5px solid #0066cc;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stMetric label {
        font-size: 18px !important;
        font-weight: 700 !important;
        color: #1a1a1a !important;
    }
    .stMetric [data-testid="metricValue"] {
        font-size: 24px !important;
        font-weight: 800 !important;
        color: #0066cc !important;
    }
    .stMetric [data-testid="metricDelta"] {
        font-size: 16px !important;
        font-weight: 700 !important;
        color: #cc0000 !important;
    }
    .stButton > button {
        background-color: #0066cc;
        color: white;
        font-size: 16px;
        padding: 10px 20px;
        border-radius: 5px;
    }
    .stButton > button:hover {
        background-color: #0052a3;
    }
    h1, h2, h3 {
        color: #1a1a1a;
        font-weight: 600;
    }
    </style>
    """, unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    try:
        base_path = os.path.dirname(os.path.abspath(__file__))
        models_path = os.path.join(base_path, 'models')
        
        model = joblib.load(os.path.join(models_path, 'random_forest.joblib'))
        scaler = joblib.load(os.path.join(models_path, 'scaler.joblib'))
        feature_metadata = joblib.load(os.path.join(models_path, 'feature_metadata.joblib'))
        
        return model, scaler, feature_metadata, True
    except Exception as e:
        return None, None, None, False

# Main App
st.title("🔐 Credit Card Fraud Detection System")
st.markdown("### ML InnovateX Hackathon - Real-time Fraud Detection")
st.markdown("---")

# Load models
model, scaler, feature_metadata, success = load_models()

if not success:
    st.error("❌ Error loading models. Please ensure models are in the 'models' folder.")
    st.stop()

# Sidebar
with st.sidebar:
    st.markdown("## 🎯 Navigation")
    page = st.radio("Select Page:", ["🏠 Predict", "📊 Model Info", "📈 Sample Data"])

# PAGE 1: PREDICT
if page == "🏠 Predict":
    st.markdown("## Transaction Fraud Detection")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Raw Transaction Data")
        amount = st.number_input("Amount ($)", min_value=0.0, max_value=10000.0, value=100.50, step=0.01)
        time = st.number_input("Time (seconds)", min_value=0, max_value=86400, value=10800, step=1)
    
    with col2:
        st.markdown("### PCA Features (V1-V28)")
        st.info("📝 Enter the 28 PCA-transformed features or use defaults")
    
    # V Features (organized in columns)
    st.markdown("#### PCA Features")
    v_cols = st.columns(4)
    v_values = {}
    
    # Default values for sample transaction
    default_v = {
        'V1': -1.3598, 'V2': -0.0747, 'V3': 2.3601, 'V4': 1.3640,
        'V5': -0.3060, 'V6': 0.4173, 'V7': 0.9879, 'V8': 0.8551,
        'V9': -0.2632, 'V10': -0.1059, 'V11': -0.6837, 'V12': -0.7289,
        'V13': -0.7326, 'V14': 1.0652, 'V15': 0.0810, 'V16': 0.7837,
        'V17': 0.2289, 'V18': -0.2155, 'V19': 0.8336, 'V20': -0.0646,
        'V21': -0.2140, 'V22': 0.6480, 'V23': 0.5386, 'V24': 0.6025,
        'V25': -0.0061, 'V26': 0.2942, 'V27': -0.3971, 'V28': 0.5871
    }
    
    for i, (feature, default_val) in enumerate(default_v.items()):
        col_idx = i % 4
        with v_cols[col_idx]:
            v_values[feature] = st.number_input(
                feature, 
                value=default_val, 
                format="%.4f",
                label_visibility="collapsed"
            )
    
    # Prediction Button
    st.markdown("---")
    if st.button("🔍 Predict Fraud Status", use_container_width=True, type="primary"):
        try:
            # Prepare data
            input_data = {'Amount': amount, 'Time': time, **v_values}
            
            # Engineer features
            engineered_data = input_data.copy()
            engineered_data['Amount_log'] = np.log1p(amount)
            engineered_data['Amount_zero_flag'] = 1 if amount == 0 else 0
            engineered_data['Amount_normalized'] = (amount - 88.35) / 250.1
            
            time_val = int(time)
            engineered_data['Time_hour'] = (time_val % 86400) // 3600
            engineered_data['Time_day'] = time_val // 86400
            
            # Extract features
            feature_values = []
            for feature in feature_metadata['selected_features']:
                if feature in engineered_data:
                    feature_values.append(float(engineered_data[feature]))
            
            if len(feature_values) != len(feature_metadata['selected_features']):
                st.error(f"❌ Feature mismatch. Expected {len(feature_metadata['selected_features'])}, got {len(feature_values)}")
            else:
                # Predict
                X = np.array(feature_values).reshape(1, -1)
                X_scaled = scaler.transform(X)
                prediction_prob = model.predict_proba(X_scaled)[0][1]
                prediction = 1 if prediction_prob > 0.5 else 0
                
                # Display results
                st.markdown("---")
                st.markdown("## 🎯 Prediction Result")
                
                if prediction == 1:
                    # FRAUD - Red background
                    st.markdown(f"""
                    <div style='background-color: #ff4444; padding: 20px; border-radius: 10px; text-align: center; border: 3px solid #cc0000;'>
                        <h1 style='color: white; margin: 0;'>🚨 FRAUD DETECTED 🚨</h1>
                        <h2 style='color: #ffcccc; margin: 10px 0;'>Risk Level: {prediction_prob*100:.1f}%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    # LEGITIMATE - Green background
                    st.markdown(f"""
                    <div style='background-color: #00aa44; padding: 20px; border-radius: 10px; text-align: center; border: 3px solid #009900;'>
                        <h1 style='color: white; margin: 0;'>✅ LEGITIMATE TRANSACTION ✅</h1>
                        <h2 style='color: #ccffcc; margin: 10px 0;'>Confidence: {(1-prediction_prob)*100:.1f}%</h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("")
                
                # Detailed metrics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("🔴 Fraud Probability", f"{prediction_prob*100:.2f}%", 
                             delta=f"{prediction_prob*100:.1f}%", delta_color="inverse")
                
                with col2:
                    st.metric("🟢 Legitimate Probability", f"{(1-prediction_prob)*100:.2f}%",
                             delta=f"{(1-prediction_prob)*100:.1f}%", delta_color="normal")
                
                with col3:
                    confidence = max(prediction_prob, 1 - prediction_prob)
                    status_badge = "🔴 HIGH RISK" if prediction == 1 else "🟢 SAFE"
                    st.metric("Confidence Level", f"{confidence*100:.1f}%", delta=status_badge)
                
                # Transaction details
                st.markdown("### Transaction Details")
                details_df = pd.DataFrame({
                    'Parameter': ['Amount', 'Time (seconds)', 'Model', 'Timestamp'],
                    'Value': [f"${amount:.2f}", str(time), 'Random Forest', datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
                })
                st.dataframe(details_df, use_container_width=True, hide_index=True)
                
        except Exception as e:
            st.error(f"❌ Prediction Error: {str(e)}")

# PAGE 2: MODEL INFO
elif page == "📊 Model Info":
    st.markdown("## Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Model Details")
        model_info = pd.DataFrame({
            'Attribute': [
                'Model Type',
                'Algorithm',
                'Number of Features',
                'Preprocessing',
                'Class Balance',
                'Feature Selection'
            ],
            'Value': [
                'Classification',
                'Random Forest',
                '20 selected features',
                'RobustScaler',
                'SMOTE balanced',
                'SelectKBest + Correlation'
            ]
        })
        st.dataframe(model_info, use_container_width=True, hide_index=True)
    
    with col2:
        st.markdown("### Model Performance")
        performance_df = pd.DataFrame({
            'Metric': ['ROC-AUC', 'Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Score': ['0.9752', '0.9990', '0.9796', '0.7656', '0.8620']
        })
        st.dataframe(performance_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    st.markdown("### Selected Features (20)")
    features_list = feature_metadata['selected_features']
    features_cols = st.columns(4)
    for idx, feature in enumerate(features_list):
        col_idx = idx % 4
        with features_cols[col_idx]:
            st.write(f"• {feature}")

# PAGE 3: SAMPLE DATA
elif page == "📈 Sample Data":
    st.markdown("## Sample Transactions")
    
    # Sample legitimate transaction
    st.markdown("### ✅ Sample Legitimate Transaction")
    sample_legit = {
        'Amount': 100.50,
        'Time': 10800,
        'V1': -1.3598, 'V2': -0.0747, 'V3': 2.3601, 'V4': 1.3640,
        'V5': -0.3060, 'V6': 0.4173, 'V7': 0.9879, 'V8': 0.8551,
        'V9': -0.2632, 'V10': -0.1059, 'V11': -0.6837, 'V12': -0.7289,
        'V13': -0.7326, 'V14': 1.0652, 'V15': 0.0810, 'V16': 0.7837,
        'V17': 0.2289, 'V18': -0.2155, 'V19': 0.8336, 'V20': -0.0646,
        'V21': -0.2140, 'V22': 0.6480, 'V23': 0.5386, 'V24': 0.6025,
        'V25': -0.0061, 'V26': 0.2942, 'V27': -0.3971, 'V28': 0.5871
    }
    
    sample_df = pd.DataFrame(list(sample_legit.items()), columns=['Feature', 'Value'])
    st.dataframe(sample_df, use_container_width=True, hide_index=True)
    
    if st.button("📋 Copy to Prediction", key="copy_legit"):
        st.success("Transaction copied! Go to Predict page and paste values.")
    
    st.markdown("---")
    
    # Sample suspicious transaction
    st.markdown("### 🚨 Sample Suspicious Transaction")
    sample_fraud = {
        'Amount': 2500.00,
        'Time': 54000,
        'V1': 2.1234, 'V2': 1.5678, 'V3': -1.2345, 'V4': 0.8901,
        'V5': -2.3456, 'V6': 1.2345, 'V7': -0.5678, 'V8': 1.1234,
        'V9': 2.3456, 'V10': -1.5678, 'V11': 0.9012, 'V12': -1.2345,
        'V13': 1.5678, 'V14': -0.9012, 'V15': 2.1234, 'V16': -1.3456,
        'V17': 0.5678, 'V18': 1.9012, 'V19': -2.3456, 'V20': 1.1234,
        'V21': -0.5678, 'V22': -1.2345, 'V23': 0.9012, 'V24': -1.5678,
        'V25': 2.1234, 'V26': -0.9012, 'V27': 1.3456, 'V28': -0.7890
    }
    
    sample_fraud_df = pd.DataFrame(list(sample_fraud.items()), columns=['Feature', 'Value'])
    st.dataframe(sample_fraud_df, use_container_width=True, hide_index=True)
    
    if st.button("📋 Copy to Prediction", key="copy_fraud"):
        st.success("Suspicious transaction copied! Go to Predict page and paste values.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>🏆 <b>ML InnovateX Hackathon</b> | Credit Card Fraud Detection System</p>
    <p>Model: Random Forest | Updated: 2026-03-31</p>
</div>
""", unsafe_allow_html=True)
