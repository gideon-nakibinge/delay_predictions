import streamlit as st
import pickle
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

# ========== PAGE CONFIG ==========
st.set_page_config(
    page_title="🏥 MediPredict Pro",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========== CUSTOM CSS ==========
st.markdown("""
<style>
    /* Main title */
    .main-header {
        font-size: 3rem !important;
        font-weight: 800;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    /* Cards */
    .card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        margin-bottom: 1.5rem;
        border-left: 5px solid #667eea;
    }
    
    /* Prediction result */
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        margin: 2rem 0;
        animation: fadeIn 1s ease-in;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 1rem 2rem;
        border-radius: 50px;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s;
        width: 100%;
    }
    
    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4);
    }
    
    /* Metrics */
    .metric-card {
        background: #f8f9fa;
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        border: 2px solid #e9ecef;
    }
    
    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Status indicators */
    .status-short { color: #10b981; font-weight: 800; }
    .status-moderate { color: #f59e0b; font-weight: 800; }
    .status-long { color: #ef4444; font-weight: 800; }
</style>
""", unsafe_allow_html=True)

# ========== LOAD MODEL ==========
@st.cache_resource
def load_model():
    try:
        with open("best_rf.pkl", "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"❌ Model loading failed: {e}")
        return None

model = load_model()

# ========== HEADER ==========
st.markdown('<h1 class="main-header">🏥 MediPredict Pro</h1>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: #6b7280; margin-bottom: 3rem;">
    <h3>Advanced Patient Wait Time Prediction System</h3>
    <p>AI-powered delay prediction using Random Forest ML model</p>
</div>
""", unsafe_allow_html=True)

# ========== SIDEBAR ==========
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3050/3050525.png", width=100)
    st.markdown("## 📊 Model Dashboard")
    
    if model:
        st.success("✅ Model Loaded Successfully")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Features", "13")
        with col2:
            st.metric("Algorithm", "RF")
        
        # Model info expander
        with st.expander("📋 Model Details"):
            st.write("**Random Forest Classifier**")
            st.write(f"Expected Features: {model.n_features_in_}")
            if hasattr(model, 'n_estimators'):
                st.write(f"Number of Trees: {model.n_estimators}")
    
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    show_details = st.toggle("Show Technical Details", value=True)
    
    st.markdown("---")
    st.markdown("""
    <div style="color: #6b7280; font-size: 0.9rem;">
    <p>⚕️ <b>MediPredict Pro v1.0</b></p>
    <p>For hospital wait time optimization</p>
    </div>
    """, unsafe_allow_html=True)

# ========== MAIN CONTENT ==========
if not model:
    st.error("⚠️ Model failed to load. Please check 'best_rf.pkl' file.")
    st.stop()

# Create tabs for better organization
tab1, tab2, tab3 = st.tabs(["📋 Patient Input", "📊 Prediction Result", "📈 Analytics"])

with tab1:
    st.markdown('<div class="card"><h3>📋 Patient Information</h3></div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 👤 Demographics")
        age = st.slider("**Age**", 0, 120, 35, help="Patient age in years")
        
        # FIXED: Gender selection with better UI
        encoded_sex = st.radio(
            "**Gender**",
            options=[0, 1],
            format_func=lambda x: "👨 Male" if x == 0 else "👩 Female",
            horizontal=True,
            help="Patient gender"
        )
        
        bmi = st.slider("**BMI**", 15.0, 50.0, 24.2, 0.1, help="Body Mass Index")
        
        st.markdown("#### 🌡️ Vital Signs")
        temperature = st.number_input("**Temperature (°F)**", 95.0, 107.0, 98.6, 0.1)
        liver_function = st.select_slider(
            "**Liver Function Test**",
            options=[1, 2, 3, 4, 5],
            value=2,
            help="1=Normal, 5=Critical"
        )
    
    with col2:
        st.markdown("#### 🏥 Visit Details")
        visit_duration = st.select_slider(
            "**Expected Visit Duration (minutes)**",
            options=[15, 30, 45, 60, 90, 120, 180],
            value=30
        )
        
        week = st.slider("**Week of Year**", 1, 52, 25,
                        help="Current week number")
        
        encoded_symptoms = st.selectbox(
            "**Primary Symptoms**",
            options=[1, 2, 3, 4],
            format_func=lambda x: {
                1: "🤒 Mild (Fever, Cough)",
                2: "😷 Moderate (Pain, Infection)",
                3: "🚨 Severe (Chest Pain, Trauma)",
                4: "⚠️ Critical (Life-threatening)"
            }[x],
            index=2
        )
        
        st.markdown("#### 🧪 Test Results")
        
        # FIXED: Better test selection with icons
        test_col1, test_col2, test_col3, test_col4 = st.columns(4)
        
        with test_col1:
            encoded_malaria_test = st.radio(
                "**Malaria**",
                [0, 1],
                format_func=lambda x: "✅ Negative" if x == 0 else "🦟 Positive",
                index=0
            )
        
        with test_col2:
            encoded_hiv_test = st.radio(
                "**HIV**",
                [0, 1],
                format_func=lambda x: "✅ Negative" if x == 0 else "🦠 Positive",
                index=0
            )
        
        with test_col3:
            encoded_pregnancy_test = st.radio(
                "**Pregnancy**",
                [0, 1],
                format_func=lambda x: "✅ Negative" if x == 0 else "🤰 Positive",
                index=1  # Default to 1 as in your example
            )
    
    st.markdown('<div class="card"><h3>🏥 Hospital Statistics</h3></div>', unsafe_allow_html=True)
    
    col3, col4 = st.columns(2)
    with col3:
        ave_dept_delay_final = st.slider(
            "**Average Department Delay (minutes)**",
            0.0, 120.0, 15.5, 0.5,
            help="Current average wait in department"
        )
    with col4:
        weekly_delay_final = st.slider(
            "**Weekly Average Delay (minutes)**",
            0.0, 120.0, 20.3, 0.5,
            help="Weekly historical average"
        )
    
    # Prediction Button
    predict_button = st.button(
        "🚀 **RUN AI PREDICTION**",
        use_container_width=True,
        type="primary"
    )

# ========== PREDICTION LOGIC ==========
if predict_button:
    with tab2:
        # Prepare input data
        input_data = pd.DataFrame([[
            age, encoded_sex, temperature, bmi, liver_function,
            visit_duration, week, encoded_malaria_test, encoded_hiv_test,
            encoded_pregnancy_test, ave_dept_delay_final, weekly_delay_final,
            encoded_symptoms
        ]], columns=[
            'age', 'encoded_sex', 'temperature', 'bmi', 'liver_function',
            'visit_duration', 'week', 'encoded_malaria_test', 'encoded_hiv_test',
            'encoded_pregnancy_test', 'ave_dept_delay_final', 'weekly_delay_final',
            'encoded_symptoms'
        ])
        
        # Make prediction
        with st.spinner("🤖 AI is predicting wait time..."):
            prediction = model.predict(input_data)[0]
        
        # ========== DISPLAY RESULT ==========
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        
        # Determine status
        if prediction < 30:
            status = "SHORT WAIT"
            status_class = "status-short"
            emoji = "⚡"
            color = "#10b981"
        elif prediction < 45:
            status = "MODERATE WAIT"
            status_class = "status-moderate"
            emoji = "🕐"
            color = "#f59e0b"
        else:
            status = "LONG WAIT"
            status_class = "status-long"
            emoji = "⏰"
            color = "#ef4444"
        
        st.markdown(f"""
        <h2 style="margin-bottom: 0.5rem;">{emoji} PREDICTED WAIT TIME</h2>
        <h1 style="font-size: 4.5rem; margin: 0;">{prediction:.1f} <span style="font-size: 2rem;">minutes</span></h1>
        <h3 class="{status_class}" style="margin-top: 1rem;">{status} • {prediction:.0f} min</h3>
        """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # ========== DETAILS EXPANDER ==========
        with st.expander("📋 **View Detailed Analysis**", expanded=True):
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                st.metric("Patient Age", f"{age} years")
                st.metric("BMI", f"{bmi}")
                st.metric("Temperature", f"{temperature}°F")
            
            with col_b:
                gender_text = "Male" if encoded_sex == 0 else "Female"
                st.metric("Gender", gender_text)
                st.metric("Symptoms", ["Mild", "Moderate", "Severe", "Critical"][encoded_symptoms-1])
                st.metric("Liver Function", f"Level {liver_function}")
            
            with col_c:
                st.metric("Department Avg", f"{ave_dept_delay_final} min")
                st.metric("Weekly Avg", f"{weekly_delay_final} min")
                st.metric("Expected Visit", f"{visit_duration} min")
        
        # ========== VISUALIZATION ==========
        st.markdown("### 📊 Wait Time Analysis")
        
        fig = go.Figure()
        
        # Add gauge chart
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=prediction,
            title={'text': "Predicted Wait Time"},
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 90]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, 30], 'color': "#d1fae5"},
                    {'range': [30, 45], 'color': "#fef3c7"},
                    {'range': [45, 90], 'color': "#fee2e2"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 45
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.markdown("## 📈 Advanced Analytics")
    
    # Feature importance if available
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'Feature': [
                'Age', 'Gender', 'Temperature', 'BMI', 'Liver Function',
                'Visit Duration', 'Week', 'Malaria Test', 'HIV Test',
                'Pregnancy Test', 'Dept Avg Delay', 'Weekly Avg Delay', 'Symptoms'
            ],
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=True)
        
        fig2 = go.Figure(go.Bar(
            x=importance_df['Importance'],
            y=importance_df['Feature'],
            orientation='h',
            marker_color='#667eea'
        ))
        
        fig2.update_layout(
            title="Feature Importance Analysis",
            height=400,
            xaxis_title="Importance Score",
            yaxis_title="Features"
        )
        
        st.plotly_chart(fig2, use_container_width=True)
    
    # Example predictions
    st.markdown("### 🎯 Quick Predictions")
    example_col1, example_col2, example_col3 = st.columns(3)
    
    with example_col1:
        if st.button("👶 Pediatric Case", use_container_width=True):
            st.session_state.age = 8
            st.session_state.encoded_symptoms = 1
    
    with example_col2:
        if st.button("👵 Geriatric Case", use_container_width=True):
            st.session_state.age = 72
            st.session_state.encoded_symptoms = 2
    
    with example_col3:
        if st.button("🚨 Emergency Case", use_container_width=True):
            st.session_state.encoded_symptoms = 4
            st.session_state.temperature = 102.5

# ========== FOOTER ==========
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #9ca3af; padding: 2rem;">
    <p>⚕️ <b>MediPredict Pro</b> • AI-Powered Healthcare Analytics</p>
    <p style="font-size: 0.9rem;">For demonstration and educational purposes only</p>
</div>
""", unsafe_allow_html=True)