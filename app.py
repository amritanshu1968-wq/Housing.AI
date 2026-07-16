import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import io
import plotly.express as px
import plotly.graph_objects as go
from utils.preprocess import clean_data, fit_preprocessor, transform_data
from utils.visualization import (
    plot_target_distribution, plot_median_income_vs_price,
    plot_geographic_scatter, plot_correlation_heatmap,
    plot_ocean_proximity_count, plot_distribution_histogram,
    plot_box_plot, plot_pair_plot, plot_scatter
)
from utils.prediction import load_ml_artifacts, predict_price

# Set page configuration
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define file paths
DATA_PATH = "housing.csv"
MODEL_PATH = "model.pkl"
MODEL_RIDGE_PATH = "model_ridge.pkl"
MODEL_DT_PATH = "model_dt.pkl"
SCALER_PATH = "scaler.pkl"
ENCODER_PATH = "encoder.pkl"
METRICS_PATH = "metrics.pkl"

# Initialize Session States
if 'theme_mode' not in st.session_state:
    st.session_state.theme_mode = "Dark Theme"

# Render sidebar configurations
st.sidebar.markdown("<h2 style='text-align: center; color: #3b82f6;'>🏠 Housing.AI</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; color: #94a3b8; font-size: 0.85rem;'>California Property Dashboard</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# Theme Mode Toggle Selection
theme_selection = st.sidebar.selectbox(
    "🌓 Theme Selector",
    ["Dark Theme", "Light Theme"]
)
st.session_state.theme_mode = theme_selection

# Dynamically inject CSS depending on selection
if st.session_state.theme_mode == "Light Theme":
    plotly_theme = "light"
    # Clean Light styling sheet
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        /* Main background override */
        .main {
            background-color: #f8fafc;
            color: #0f172a;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #f1f5f9 !important;
            border-right: 1px solid #e2e8f0;
        }
        
        /* Light cards */
        .glass-card {
            background: #ffffff;
            border-radius: 16px;
            border: 1px solid #e2e8f0;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 4px 20px 0 rgba(15, 23, 42, 0.05);
            transition: all 0.3s ease;
            color: #1e293b;
        }
        
        .glass-card:hover {
            transform: translateY(-4px);
            border-color: #3b82f6;
            box-shadow: 0 10px 30px 0 rgba(15, 23, 42, 0.08);
        }
        
        /* Light metric cards */
        .metric-container {
            display: flex;
            justify-content: space-between;
            gap: 15px;
            margin-bottom: 25px;
        }
        
        .custom-metric {
            flex: 1;
            background: linear-gradient(135deg, #ffffff, #f8fafc);
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 20px;
            text-align: center;
            transition: all 0.3s ease;
            color: #0f172a;
            box-shadow: 0 4px 15px rgba(0,0,0,0.03);
        }
        
        .custom-metric:hover {
            transform: translateY(-5px);
            border-color: #f59e0b;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.06);
        }
        
        .metric-val {
            font-size: 2.2rem;
            font-weight: 700;
            background: linear-gradient(90deg, #2563eb, #3b82f6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 5px 0;
        }
        
        .metric-lbl {
            font-size: 0.85rem;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            font-weight: 600;
        }
        
        /* Hero section light */
        .hero-section {
            background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
            border-radius: 20px;
            padding: 40px;
            margin-bottom: 30px;
            border: 1px solid #bfdbfe;
            box-shadow: 0 10px 30px rgba(37, 99, 235, 0.05);
        }
        
        .hero-title {
            font-size: 2.8rem;
            font-weight: 800;
            color: #1e3a8a;
            margin-bottom: 10px;
        }
        
        .hero-subtitle {
            font-size: 1.2rem;
            color: #1e40af;
            max-width: 800px;
            font-weight: 400;
            line-height: 1.6;
        }
        
        /* Price highlight card */
        .price-card {
            background: #ffffff;
            border: 2px solid #d97706;
            border-radius: 16px;
            padding: 30px;
            text-align: center;
            box-shadow: 0 8px 25px rgba(217, 119, 6, 0.1);
        }
        
        .price-value {
            font-size: 3.5rem;
            font-weight: 800;
            color: #d97706;
        }
        
        .fade-in {
            animation: fadeIn 0.8s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }
    </style>
    """, unsafe_allow_html=True)
else:
    plotly_theme = "dark"
    # Dark glassmorphism styling sheet
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        .main {
            background-color: #0f172a;
            color: #f8fafc;
        }
        
        section[data-testid="stSidebar"] {
            background-color: #1e293b !important;
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }
        
        .glass-card {
            background: rgba(30, 41, 59, 0.45);
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(12px);
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 10px 30px 0 rgba(0, 0, 0, 0.25);
            transition: all 0.3s ease;
            color: #f8fafc;
        }
        
        .glass-card:hover {
            transform: translateY(-4px);
            border-color: rgba(59, 130, 246, 0.4);
            box-shadow: 0 15px 35px 0 rgba(0, 0, 0, 0.35);
        }
        
        .metric-container {
            display: flex;
            justify-content: space-between;
            gap: 15px;
            margin-bottom: 25px;
        }
        
        .custom-metric {
            flex: 1;
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.9));
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 14px;
            padding: 20px;
            text-align: center;
            transition: all 0.3s ease;
            color: #f8fafc;
        }
        
        .custom-metric:hover {
            transform: translateY(-5px);
            border-color: rgba(245, 158, 11, 0.5);
            box-shadow: 0 12px 25px rgba(0, 0, 0, 0.4);
        }
        
        .metric-val {
            font-size: 2.2rem;
            font-weight: 700;
            background: linear-gradient(90deg, #3b82f6, #60a5fa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 5px 0;
        }
        
        .metric-lbl {
            font-size: 0.85rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            font-weight: 500;
        }
        
        .hero-section {
            background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%);
            border-radius: 20px;
            padding: 40px;
            margin-bottom: 30px;
            border: 1px solid rgba(99, 102, 241, 0.15);
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.4);
        }
        
        .hero-title {
            font-size: 2.8rem;
            font-weight: 800;
            color: #ffffff;
            margin-bottom: 10px;
        }
        
        .hero-subtitle {
            font-size: 1.2rem;
            color: #cbd5e1;
            max-width: 800px;
            font-weight: 300;
            line-height: 1.6;
        }
        
        .price-card {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 2px solid #f59e0b;
            border-radius: 16px;
            padding: 30px;
            text-align: center;
            box-shadow: 0 0 30px rgba(245, 158, 11, 0.25);
        }
        
        .price-value {
            font-size: 3.5rem;
            font-weight: 800;
            color: #f59e0b;
        }
        
        .fade-in {
            animation: fadeIn 0.8s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }
    </style>
    """, unsafe_allow_html=True)

# Navigation radio list
page = st.sidebar.radio(
    "Navigation Menu",
    [
        "🏠 Home",
        "📂 Dataset",
        "🧹 Data Cleaning",
        "📊 Exploratory Data Analysis",
        "📈 Insights",
        "🤖 Model Training",
        "📉 Evaluation",
        "💰 Predict House Price",
        "ℹ️ About"
    ]
)

# Helper load functions
def load_metrics():
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, 'rb') as f:
                return pickle.load(f)
        except Exception:
            return None
    return None

@st.cache_data
def get_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

df = get_dataset()
metrics = load_metrics()

#added temporarily   
st.write("Dataset:", df is not None)
st.write("Metrics:", metrics)

# Check if model files exist
models_exist = (
    os.path.exists(MODEL_PATH) and 
    os.path.exists(MODEL_RIDGE_PATH) and 
    os.path.exists(MODEL_DT_PATH) and
    os.path.exists(SCALER_PATH) and 
    os.path.exists(ENCODER_PATH)
)

# =====================================================================
# PAGE: 🏠 HOME
# =====================================================================
if page == "🏠 Home":
    st.markdown('<div class="hero-section fade-in">', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">House Price Prediction Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Deploying machine learning to evaluate real estate valuation trends across California. Explore historical datasets, examine feature insights, retrain regression pipelines, and predict house values with high fidelity.</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<h3 style="margin-bottom: 15px;">Dataset & Model Overview</h3>', unsafe_allow_html=True)
    
    if df is not None:
        num_rows = df.shape[0]
        avg_price = df["median_house_value"].mean()
        avg_income = df["median_income"].mean()
        
        # Load R2 of decision tree or linear regression
        r2_val = 0.6293
        if metrics and "lr" in metrics:
            r2_val = metrics["lr"]["r2"]
        
        st.markdown(f"""
        <div class="metric-container fade-in">
            <div class="custom-metric">
                <div class="metric-lbl">Total Records</div>
                <div class="metric-val">{num_rows:,}</div>
                <div style="font-size: 0.8rem; opacity: 0.7;">California Blocks</div>
            </div>
            <div class="custom-metric">
                <div class="metric-lbl">Average Valuation</div>
                <div class="metric-val">${avg_price:,.2f}</div>
                <div style="font-size: 0.8rem; opacity: 0.7;">Target Variable</div>
            </div>
            <div class="custom-metric">
                <div class="metric-lbl">Average Income</div>
                <div class="metric-val">${avg_income*10:,.2f}k</div>
                <div style="font-size: 0.8rem; opacity: 0.7;">Median Household Income</div>
            </div>
            <div class="custom-metric">
                <div class="metric-lbl">Linear Model R²</div>
                <div class="metric-val">{r2_val*100:.1f}%</div>
                <div style="font-size: 0.8rem; opacity: 0.7;">Variance Explained</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("⚠️ Warning: California dataset (`housing.csv`) not found. Please verify project setup.")
        
    st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
    st.markdown("### 🏗️ Architectural Concept & Custom Enhancements", unsafe_allow_html=True)
    st.markdown(f"""
    This dashboard represents a robust full-stack ML product loaded with premium analytic capabilities:
    1. **🌓 Dual-Theme Support**: Easily toggle between Dark and Light mode. CSS elements and Plotly templates adjust on the fly.
    2. **🤖 Multi-Model Comparison**: Evaluates Ordinary Least Squares (OLS), Ridge Regression, and a Decision Tree Regressor side-by-side.
    3. **🔍 Explainable AI (XAI)**: Visualizes the local contribution of inputs to Linear/Ridge predictions.
    4. **📈 What-If Sensitivity**: Dynamic charts indicating house value sensitivity relative to shifting household income.
    5. **📍 Location Presets**: Choose a major California city to instantly pull coordinates (Latitude/Longitude).
    
    *Current Theme mode selected:* **{st.session_state.theme_mode}**
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================================
# PAGE: 📂 DATASET
# =====================================================================
elif page == "📂 Dataset":
    st.markdown("<h2 class='fade-in'>📂 California Housing Dataset</h2>", unsafe_allow_html=True)
    st.markdown("<p class='fade-in'>Inspect coordinates, housing metrics, socio-economic factors, or load files for batch processing.</p>", unsafe_allow_html=True)
    
    if df is not None:
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.markdown("### Raw Dataset Preview (100 Rows)")
        st.dataframe(df.head(100), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("### Dataset Details")
            st.write(f"- **Total Rows:** {df.shape[0]}")
            st.write(f"- **Total Columns:** {df.shape[1]}")
            st.write(f"- **Categorical Features:** ocean_proximity (5 classes)")
            st.write(f"- **Numerical Features:** longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households, median_income")
            
            # Download dataset
            csv_data = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download housing.csv Dataset",
                data=csv_data,
                file_name="housing.csv",
                mime="text/csv",
            )
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("### Schema & Types")
            types_df = pd.DataFrame(df.dtypes, columns=["Data Type"]).astype(str)
            st.table(types_df)
            st.markdown('</div>', unsafe_allow_html=True)
            
        # Batch Predict
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 📤 Upload New Dataset for Batch Prediction")
        st.markdown("Upload a custom housing CSV file to predict property values for all records at once.")
        
        # Selected Model for Batch
        if models_exist:
            batch_model_name = st.selectbox(
                "Select Model to run Batch Predictions",
                ["Linear Regression", "Ridge Regression", "Decision Tree"]
            )
            
            uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
            if uploaded_file is not None:
                try:
                    uploaded_df = pd.read_csv(uploaded_file)
                    st.success("File uploaded successfully!")
                    
                    # Columns check
                    req_cols = [
                        "longitude", "latitude", "housing_median_age", 
                        "total_rooms", "total_bedrooms", "population", 
                        "households", "median_income", "ocean_proximity"
                    ]
                    missing = [c for c in req_cols if c not in uploaded_df.columns]
                    
                    if len(missing) == 0:
                        # Determine model path
                        m_path = MODEL_PATH
                        if batch_model_name == "Ridge Regression":
                            m_path = MODEL_RIDGE_PATH
                        elif batch_model_name == "Decision Tree":
                            m_path = MODEL_DT_PATH
                            
                        model, imputer, scaler, encoder = load_ml_artifacts(
                            m_path, SCALER_PATH, ENCODER_PATH
                        )
                        
                        numerical_cols = [c for c in req_cols if c != "ocean_proximity"]
                        categorical_cols = ["ocean_proximity"]
                        
                        pred_df = uploaded_df[req_cols].copy()
                        X_proc, _ = transform_data(
                            pred_df, imputer, scaler, encoder, numerical_cols, categorical_cols
                        )
                        
                        batch_preds = model.predict(X_proc)
                        batch_preds = np.clip(batch_preds, 10000, None)
                        
                        uploaded_df[f"predicted_price_{batch_model_name.replace(' ', '_').lower()}"] = batch_preds
                        
                        st.markdown("#### Predictions Computed Successfully!")
                        st.dataframe(uploaded_df.head(100), use_container_width=True)
                        
                        # Download results
                        results_csv = uploaded_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Batch Prediction Results",
                            data=results_csv,
                            file_name="batch_predictions_result.csv",
                            mime="text/csv"
                        )
                    else:
                        st.error(f"Prediction aborted. Missing required columns: {missing}")
                except Exception as e:
                    st.error(f"Error compiling prediction: {str(e)}")
        else:
            st.info("Train the models first to enable batch uploads.")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.error("No dataset available.")

# =====================================================================
# PAGE: 🧹 DATA CLEANING
# =====================================================================
elif page == "🧹 Data Cleaning":
    st.markdown("<h2 class='fade-in'>🧹 Preprocessing & Data Cleaning</h2>", unsafe_allow_html=True)
    st.markdown("<p class='fade-in'>View diagnostics on missing values, duplicate checks, and how the preprocessing pipelines clean raw data.</p>", unsafe_allow_html=True)
    
    if df is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("### Missing Value Audit")
            missing_count = df.isnull().sum()
            missing_df = pd.DataFrame(missing_count, columns=["Missing Count"])
            missing_df["Missing %"] = (missing_df["Missing Count"] / len(df)) * 100
            st.dataframe(missing_df, use_container_width=True)
            st.markdown("""
            - `total_bedrooms` is the only column containing null values (207 records / 1.0%).
            - Imputation strategy: **Median Imputation** is applied. We fit the median on training data (~435.0) and use it to replace missing values.
            """)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("### Duplicate Rows Analysis")
            dups = df.duplicated().sum()
            st.write(f"- **Duplicate row count:** {dups}")
            st.write(f"- **Handling:** Duplicates are filtered out using `drop_duplicates` to ensure training sets are independent.")
            st.markdown('</div>', unsafe_allow_html=True)
            
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### Cleaning & Encoding Pipelines")
        st.markdown("""
        To avoid data leakage, preprocessing is divided into fit and transform:
        - **Imputer**: Fits a `SimpleImputer(strategy='median')` on numerical training data.
        - **Scaler**: Fits a `StandardScaler()` to convert variables to $Z$-scores.
        - **One Hot Encoder**: Fits a `OneHotEncoder(handle_unknown='ignore')` mapping `ocean_proximity` to binary columns.
        """)
        
        # Display sample output
        test_df = df.copy()
        imputer_dummy, scaler_dummy, encoder_dummy = fit_preprocessor(
            test_df, 
            ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms", "population", "households", "median_income"],
            ["ocean_proximity"]
        )
        X_p, f_names = transform_data(
            test_df.head(5), 
            imputer_dummy, scaler_dummy, encoder_dummy,
            ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms", "population", "households", "median_income"],
            ["ocean_proximity"]
        )
        st.markdown("#### Sample Preprocessed Array (Mapped back to Pandas DataFrame)")
        st.dataframe(pd.DataFrame(X_p, columns=f_names), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.error("No dataset available.")

# =====================================================================
# PAGE: 📊 EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================================
elif page == "📊 Exploratory Data Analysis":
    st.markdown("<h2 class='fade-in'>📊 Interactive Exploratory Data Analysis</h2>", unsafe_allow_html=True)
    st.markdown("<p class='fade-in'>Explore geographical data patterns, correlations, and feature distributions. Charts adjust automatically to light/dark themes.</p>", unsafe_allow_html=True)
    
    if df is not None:
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🎯 Price & Income", 
            "🌍 Geographical Map", 
            "📊 Feature Distributions", 
            "🔥 Correlations",
            "🔀 Pair Matrix"
        ])
        
        with tab1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(plot_target_distribution(df, theme=plotly_theme), use_container_width=True)
            with c2:
                st.plotly_chart(plot_median_income_vs_price(df, theme=plotly_theme), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with tab2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.plotly_chart(plot_geographic_scatter(df, theme=plotly_theme), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with tab3:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            col_sel, col_chart = st.columns([1, 3])
            with col_sel:
                selected_col = st.selectbox(
                    "Choose Feature to view:",
                    ["housing_median_age", "total_rooms", "total_bedrooms", "population", "households", "median_income", "ocean_proximity"]
                )
                bins_sel = st.slider("Bins size", 5, 100, 30)
            with col_chart:
                if selected_col == "ocean_proximity":
                    st.plotly_chart(plot_ocean_proximity_count(df, theme=plotly_theme), use_container_width=True)
                else:
                    st.plotly_chart(plot_distribution_histogram(df, selected_col, bins=bins_sel, theme=plotly_theme), use_container_width=True)
                    st.plotly_chart(plot_box_plot(df, selected_col, theme=plotly_theme), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with tab4:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.plotly_chart(plot_correlation_heatmap(df, theme=plotly_theme), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with tab5:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            columns_subset = st.multiselect(
                "Select variables to include in the pair-plot matrix",
                ["median_house_value", "median_income", "housing_median_age", "total_rooms", "population"],
                default=["median_house_value", "median_income", "housing_median_age"]
            )
            if len(columns_subset) >= 2:
                st.plotly_chart(plot_pair_plot(df, columns_subset, theme=plotly_theme), use_container_width=True)
            else:
                st.info("Select at least 2 variables to visualize the matrix.")
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.error("No dataset available.")

# =====================================================================
# PAGE: 📈 INSIGHTS
# =====================================================================
elif page == "📈 Insights":
    st.markdown("<h2 class='fade-in'>📈 Automated Business Insights</h2>", unsafe_allow_html=True)
    st.markdown("<p class='fade-in'>Discover descriptive findings, geographic cluster notes, and model feature importances.</p>", unsafe_allow_html=True)
    
    if df is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("### Descriptive Highlights")
            avg_p = df["median_house_value"].mean()
            price_outliers = (df["median_house_value"] >= 500000).sum()
            income_outliers = (np.abs((df["median_income"] - df["median_income"].mean()) / df["median_income"].std()) > 3).sum()
            
            st.write(f"1. **Valuation Ceiling**: The average price is **${avg_p:,.2f}**. The target has a sharp spike at **$500,001**, which marks a capping threshold during data collection. There are **{price_outliers:,}** records at this limit.")
            st.write(f"2. **Income correlation**: Socio-economic income tracks as the strongest predictor of house values (r = 0.69).")
            st.write(f"3. **Extreme Outliers**: Found **{income_outliers}** records with extremely high median household incomes (Z-score > 3).")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("### Ocean Proximity Premiums")
            ocean_avg = df.groupby("ocean_proximity")["median_house_value"].agg(["mean", "count"]).reset_index().sort_values("mean", ascending=False)
            ocean_avg.columns = ["Proximity", "Average Price ($)", "Properties Count"]
            st.dataframe(ocean_avg, use_container_width=True)
            st.write("Properties labeled `ISLAND`, `NEAR OCEAN`, or `NEAR BAY` carry massive coastal premiums, while `INLAND` properties carry a significant location discount.")
            st.markdown('</div>', unsafe_allow_html=True)
            
        # Model-based importance / coefficient weights
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 🤖 Regression-Based Feature Importance (Linear)")
        if metrics and "lr" in metrics:
            coefs = metrics["lr"]["coefficients"]
            importance_df = pd.DataFrame([
                {"Feature": f.replace("ocean_proximity_", "Ocean: ").replace("_", " ").title(), "Coefficient": val, "Abs_Coef": abs(val)} 
                for f, val in coefs.items()
            ]).sort_values("Abs_Coef", ascending=False)
            
            col_chart, col_explain = st.columns([3, 2])
            with col_chart:
                fig = px.bar(
                    importance_df,
                    x="Feature",
                    y="Coefficient",
                    color="Coefficient",
                    title="Regression Parameter Weights magnitude and direction",
                    color_continuous_scale="RdBu_r",
                    template="plotly_dark" if plotly_theme == "dark" else "plotly_white"
                )
                fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
            with col_explain:
                st.markdown("#### Key Coefficients Explained:")
                st.write("- **Ocean (Island)**: Dramatic positive weight (+117.2k). Shows high coastal scarcity value.")
                st.write("- **Median Income**: Strongest numerical predictor (+75.1k per unit change). Indicates household income drives valuations.")
                st.write("- **Ocean (Inland)**: Large negative weight (-58.7k). Reflects the inland location discount.")
                st.write("- **Location Coordinates**: Both Longitude (-53.8k) and Latitude (-54.4k) have negative weights. Valuation drops as locations move north and east (inland).")
        else:
            st.info("Train the model on the Model Training page to see regression importance weights.")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.error("No dataset available.")

# =====================================================================
# PAGE: 🤖 MODEL TRAINING
# =====================================================================
elif page == "🤖 Model Training":
    st.markdown("<h2 class='fade-in'>🤖 Model Training Control Center</h2>", unsafe_allow_html=True)
    st.markdown("<p class='fade-in'>Retrain Ordinary Linear, Ridge, and Decision Tree Regressor models on-the-fly and inspect parameters.</p>", unsafe_allow_html=True)
    
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### Retrain ML Models")
    st.markdown("Click below to execute `train_model.py` dynamically on the current dataset.")
    
    if st.button("🚀 Execute Training Pipeline"):
        progress_text = "Retraining in progress. Splitting, scaling, fitting, and serializing models..."
        my_bar = st.progress(0, text=progress_text)
        
        try:
            from train_model import train_and_save_model
            my_bar.progress(30, text="Preprocessing and fitting imputer...")
            new_metrics = train_and_save_model()
            my_bar.progress(80, text="Fitting linear and non-linear regressions...")
            metrics = new_metrics
            my_bar.progress(100, text="Models trained successfully!")
            st.balloons()
            st.success("Ordinary Linear Regression, Ridge, and Decision Tree models successfully fitted and pickled!")
        except Exception as e:
            st.error(f"Error during training execution: {str(e)}")
            
    st.markdown('</div>', unsafe_allow_html=True)
    
    if metrics:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### Linear Regression Formula Parameters")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("#### Intercept")
            st.info(f"Intercept ($\\theta_0$): **{metrics['lr']['intercept']:.4f}**")
            st.write(f"- Total Features: {len(metrics['lr']['coefficients'])}")
        with c2:
            st.markdown("#### Coefficients Table")
            coef_df = pd.DataFrame(
                metrics["lr"]["coefficients"].items(),
                columns=["Feature", "Weight (Coefficient)"]
            )
            st.dataframe(coef_df, use_container_width=True)
            
        st.markdown("---")
        st.markdown("#### Fitted Formula (Linear Model)")
        st.code(metrics["lr"]["equation"], language="python")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("No model parameters found. Run training above.")

# =====================================================================
# PAGE: 📉 EVALUATION
# =====================================================================
elif page == "📉 Evaluation":
    st.markdown("<h2 class='fade-in'>📉 Model Performance & Comparison</h2>", unsafe_allow_html=True)
    st.markdown("<p class='fade-in'>Examine regression performance metrics side-by-side on our 20% test partition.</p>", unsafe_allow_html=True)
    
    if metrics:
        # Comparison Table
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### Comparative Performance Summary")
        
        comp_data = {
            "Model Name": ["Ordinary Least Squares (Linear)", "Ridge Regression (L2)", "Decision Tree (Depth 8)"],
            "R² Score": [metrics["lr"]["r2"], metrics["ridge"]["r2"], metrics["dt"]["r2"]],
            "Adjusted R²": [metrics["lr"]["adj_r2"], metrics["ridge"]["adj_r2"], metrics["dt"]["adj_r2"]],
            "Mean Absolute Error (MAE)": [metrics["lr"]["mae"], metrics["ridge"]["mae"], metrics["dt"]["mae"]],
            "Root Mean Sq. Error (RMSE)": [metrics["lr"]["rmse"], metrics["ridge"]["rmse"], metrics["dt"]["rmse"]]
        }
        comp_df = pd.DataFrame(comp_data)
        st.dataframe(comp_df.style.highlight_max(subset=["R² Score", "Adjusted R²"], color="#15803d" if st.session_state.theme_mode == "Dark Theme" else "#86efac")
                            .highlight_min(subset=["Mean Absolute Error (MAE)", "Root Mean Sq. Error (RMSE)"], color="#15803d" if st.session_state.theme_mode == "Dark Theme" else "#86efac"), 
                     use_container_width=True)
        
        # Display comparison chart
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(
            x=comp_df["Model Name"],
            y=comp_df["R² Score"] * 100,
            text=[f"{val*100:.2f}%" for val in comp_df["R² Score"]],
            textposition="auto",
            marker_color=["#3b82f6", "#60a5fa", "#ec4899"],
            name="R² Score (%)"
        ))
        fig_comp.update_layout(
            title="Goodness of Fit ($R^2$ Score % Comparison)",
            yaxis=dict(title="R² Score (%)", range=[0, 100]),
            template="plotly_dark" if plotly_theme == "dark" else "plotly_white",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_comp, use_container_width=True)
        st.markdown("""
        > **ML Analysis**: The **Decision Tree Regressor (Depth 8)** significantly outperforms the linear models. 
        > By capturing non-linear relationships and interactions (such as the localized clustering of latitude/longitude and income limits), 
        > it elevates the explained variance ($R^2$) from **~62.9%** to **~70.2%** and reduces the RMSE error from **~$69.7k** to **~$62.5k**.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Residuals Diagnostic charts
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### Residuals Diagnostic Plots (OLS Model)")
        
        if models_exist and df is not None:
            try:
                from sklearn.model_selection import train_test_split
                numerical_cols = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms", "population", "households", "median_income"]
                categorical_cols = ["ocean_proximity"]
                
                df_cleaned, _ = clean_data(df)
                X = df_cleaned[numerical_cols + categorical_cols]
                y = df_cleaned["median_house_value"]
                
                _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                model, imputer, scaler, encoder = load_ml_artifacts(MODEL_PATH, SCALER_PATH, ENCODER_PATH)
                X_test_proc, _ = transform_data(X_test, imputer, scaler, encoder, numerical_cols, categorical_cols)
                
                y_pred = model.predict(X_test_proc)
                y_pred = np.clip(y_pred, 10000, None)
                residuals = y_test - y_pred
                
                c_c1, c_c2 = st.columns(2)
                with c_c1:
                    fig1 = px.scatter(
                        pd.DataFrame({"Actual": y_test, "Predicted": y_pred}).sample(min(len(y_test), 1000)),
                        x="Actual", y="Predicted",
                        opacity=0.4,
                        title="Actual vs. Predicted Valuation (Sample of 1000 points)",
                        template="plotly_dark" if plotly_theme == "dark" else "plotly_white"
                    )
                    min_val = min(y_test.min(), y_pred.min())
                    max_val = max(y_test.max(), y_pred.max())
                    fig1.add_shape(
                        type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val,
                        line=dict(color="#f59e0b", dash="dash", width=2)
                    )
                    fig1.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig1, use_container_width=True)
                with c_c2:
                    fig2 = px.histogram(
                        pd.DataFrame({"Residuals": residuals}),
                        x="Residuals",
                        nbins=50,
                        title="Residual Distribution (Normality check)",
                        color_discrete_sequence=["#ec4899"],
                        template="plotly_dark" if plotly_theme == "dark" else "plotly_white"
                    )
                    fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig2, use_container_width=True)
            except Exception as e:
                st.error(f"Error compiling evaluation visuals: {str(e)}")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("Evaluation metrics unavailable. Please train models.")

# =====================================================================
# PAGE: 💰 PREDICT HOUSE PRICE
# =====================================================================
elif page == "💰 Predict House Price":
    st.markdown("<h2 class='fade-in'>💰 Property Valuation Calculator</h2>", unsafe_allow_html=True)
    st.markdown("<p class='fade-in'>Input property details, choose a preset city to autofill coordinates, and select your ML model predictor.</p>", unsafe_allow_html=True)
    
    if models_exist:
        # Load artifacts based on model selected
        col_inputs, col_results = st.columns([5, 4])
        
        with col_inputs:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("### Input Regional Parameters")
            
            # City coordinates preset
            city_preset = st.selectbox(
                "📍 Select California City Preset (Optional)",
                ["-- Custom / Manual Coordinates --", "Los Angeles", "San Francisco", "San Diego", "Sacramento", "Fresno"]
            )
            
            # Setup defaults based on city
            if city_preset == "Los Angeles":
                def_lat, def_lon = 34.05, -118.24
            elif city_preset == "San Francisco":
                def_lat, def_lon = 37.77, -122.42
            elif city_preset == "San Diego":
                def_lat, def_lon = 32.71, -117.16
            elif city_preset == "Sacramento":
                def_lat, def_lon = 38.58, -121.49
            elif city_preset == "Fresno":
                def_lat, def_lon = 36.75, -119.77
            else:
                def_lat, def_lon = 35.63, -119.56
                
            ci1, ci2 = st.columns(2)
            with ci1:
                longitude = st.number_input(
                    "Longitude", 
                    min_value=-125.0, max_value=-114.0, value=def_lon, step=0.01,
                    help="California longitude: -124.3 to -114.3"
                )
                housing_median_age = st.slider(
                    "Housing Median Age (years)", 
                    min_value=1, max_value=100, value=28
                )
                total_rooms = st.number_input(
                    "Total Rooms", 
                    min_value=2, max_value=40000, value=2635, step=10
                )
                population = st.number_input(
                    "Population", 
                    min_value=3, max_value=36000, value=1425, step=10
                )
            with ci2:
                latitude = st.number_input(
                    "Latitude", 
                    min_value=32.0, max_value=42.0, value=def_lat, step=0.01,
                    help="California latitude: 32.5 to 41.95"
                )
                median_income = st.number_input(
                    "Median Income (tens of thousands $)", 
                    min_value=0.5, max_value=15.0, value=3.87, step=0.1,
                    help="E.g. 3.87 = $38,700/year"
                )
                total_bedrooms = st.number_input(
                    "Total Bedrooms", 
                    min_value=1, max_value=7000, value=537, step=5
                )
                households = st.number_input(
                    "Households", 
                    min_value=1, max_value=6000, value=499, step=5
                )
                
            ocean_proximity = st.selectbox(
                "Ocean Proximity Category",
                ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]
            )
            
            st.markdown("---")
            selected_model_type = st.selectbox(
                "🤖 Choose Prediction Model",
                ["Linear Regression", "Ridge Regression", "Decision Tree"]
            )
            
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_results:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("### Estimation Engine")
            
            predict_btn = st.button("💰 Estimate Property Value", use_container_width=True)
            
            if predict_btn or 'last_pred_val' in st.session_state:
                # Load model path
                model_file = MODEL_PATH
                if selected_model_type == "Ridge Regression":
                    model_file = MODEL_RIDGE_PATH
                elif selected_model_type == "Decision Tree":
                    model_file = MODEL_DT_PATH
                    
                model, imputer, scaler, encoder = load_ml_artifacts(
                    model_file, SCALER_PATH, ENCODER_PATH
                )
                
                input_data = {
                    "longitude": longitude,
                    "latitude": latitude,
                    "housing_median_age": housing_median_age,
                    "total_rooms": total_rooms,
                    "total_bedrooms": total_bedrooms,
                    "population": population,
                    "households": households,
                    "median_income": median_income,
                    "ocean_proximity": ocean_proximity
                }
                
                numerical_cols = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms", "population", "households", "median_income"]
                categorical_cols = ["ocean_proximity"]
                
                # Execute prediction
                pred_price, explanations, conf_msg, conf_type = predict_price(
                    model, imputer, scaler, encoder, input_data, numerical_cols, categorical_cols
                )
                
                st.markdown('<div class="price-card animate-fade-in">', unsafe_allow_html=True)
                st.markdown('<div class="metric-lbl">Estimated House Valuation</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="price-value">${pred_price:,.2f}</div>', unsafe_allow_html=True)
                st.markdown(f'<div style="font-size: 0.85rem; opacity: 0.7; margin-top: 5px;">Model: {selected_model_type}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
                st.write("")
                
                if conf_type == "success":
                    st.success(conf_msg)
                else:
                    st.warning(conf_msg)
                    
                # -----------------------------------------------------
                # UNIQUE FEATURE: Explainable AI Local Contributions
                # -----------------------------------------------------
                if len(explanations) > 0:
                    st.markdown("#### 🔍 Explainable AI (Local Contributions)")
                    st.markdown("This chart explains how each individual factor shifts the price relative to the average property baseline.")
                    
                    exp_df = pd.DataFrame(explanations.items(), columns=["Feature", "Contribution"]).sort_values("Contribution")
                    exp_df["Feature"] = exp_df["Feature"].apply(lambda x: x.replace("ocean_proximity_", "Ocean: ").replace("_", " ").title())
                    
                    # Style color bars
                    exp_df["Direction"] = exp_df["Contribution"].apply(lambda x: "Increases Value" if x >= 0 else "Decreases Value")
                    
                    fig_exp = px.bar(
                        exp_df,
                        y="Feature",
                        x="Contribution",
                        color="Direction",
                        orientation="h",
                        color_discrete_map={"Increases Value": "#22c55e", "Decreases Value": "#ef4444"},
                        template="plotly_dark" if plotly_theme == "dark" else "plotly_white"
                    )
                    fig_exp.update_layout(
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="Price Shift ($)"),
                        yaxis=dict(title=""),
                        showlegend=False
                    )
                    st.plotly_chart(fig_exp, use_container_width=True)
                else:
                    st.markdown("#### 🔍 Explainable AI (Local Contributions)")
                    st.info("Decision Tree models do not have additive coefficients. Feature contribution charts are only available for Linear and Ridge Regression models.")
                
                # -----------------------------------------------------
                # UNIQUE FEATURE: What-If Sensitivity Analysis
                # -----------------------------------------------------
                st.markdown("#### 📈 What-If Sensitivity (Median Income)")
                st.markdown("Hold other inputs constant and see how property valuation shifts as the median neighborhood income changes:")
                
                incomes_range = np.linspace(1.0, 15.0, 30)
                what_if_preds = []
                
                for inc in incomes_range:
                    temp_input = input_data.copy()
                    temp_input["median_income"] = inc
                    
                    # transform
                    temp_df = pd.DataFrame([temp_input])
                    num_d = temp_df[numerical_cols]
                    cat_d = temp_df[categorical_cols]
                    
                    num_im = imputer.transform(num_d)
                    num_sc = scaler.transform(num_im)
                    cat_enc = encoder.transform(cat_d)
                    X_p = np.hstack((num_sc, cat_enc))
                    
                    temp_pred = model.predict(X_p)[0]
                    what_if_preds.append(max(temp_pred, 10000.0))
                    
                what_if_df = pd.DataFrame({
                    "Median Income ($10k Units)": incomes_range,
                    "Predicted House Value ($)": what_if_preds
                })
                
                fig_wi = px.line(
                    what_if_df,
                    x="Median Income ($10k Units)",
                    y="Predicted House Value ($)",
                    template="plotly_dark" if plotly_theme == "dark" else "plotly_white",
                    color_discrete_sequence=["#f59e0b"]
                )
                fig_wi.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                # Add vertical marker showing user's input income
                fig_wi.add_vline(x=median_income, line_width=2, line_dash="dash", line_color="#3b82f6")
                st.plotly_chart(fig_wi, use_container_width=True)
                
                # Download Report
                report_df = pd.DataFrame([input_data])
                report_df["model_selected"] = selected_model_type
                report_df["predicted_value"] = pred_price
                report_csv = report_df.to_csv(index=False).encode('utf-8')
                
                st.download_button(
                    label="📥 Download Valuation Report",
                    data=report_csv,
                    file_name="valuation_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
            else:
                st.info("Change parameters on the left and click 'Estimate Property Value' to see results.")
                
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.error("Model pickles not found. Run model training first.")

# =====================================================================
# PAGE: ℹ️ ABOUT
# =====================================================================
elif page == "ℹ️ About":
    st.markdown("<h2 class='fade-in'>ℹ️ About California Housing Dashboard</h2>", unsafe_allow_html=True)
    
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### Model Explanations")
    st.markdown(r"""
    #### 1. Ordinary Least Squares (OLS) Linear Regression
    Linear Regression models target variable ($y$) as a linear combination of features:
    $$y = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n + \epsilon$$
    To fit weights, it minimizes the **Mean Squared Error (MSE)** Cost Function:
    $$J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} \left( h_\theta(x^{(i)}) - y^{(i)} \right)^2$$
    It employs the closed-form normal equation:
    $$\theta = (X^T X)^{-1} X^T y$$

    #### 2. Ridge Regression (L2 Regularization)
    Ridge Regression introduces L2 regularization to control model weights and mitigate multicollinearity:
    $$J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} \left( h_\theta(x^{(i)}) - y^{(i)} \right)^2 + \lambda \sum_{j=1}^{n} \theta_j^2$$
    Where $\lambda$ represents the penalty factor. This shrinks feature weights towards zero, smoothing out predictions.

    #### 3. Decision Tree Regressor
    A non-linear model that recursively splits the dataset into subsets based on feature criteria. Splits are determined to minimize the variance (MSE) in target values:
    $$\text{Variance Reduction} = \text{Var}(T) - \sum \frac{|T_i|}{|T|} \text{Var}(T_i)$$
    - **Advantages**: Captures complex, localized relationships (such as latitude/longitude clusters) without requiring scale transforms.
    - **Depth Limit**: Capped at `max_depth=8` to avoid overfitting.
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### Technologies & Libraries Used")
    st.markdown("""
    * **Python**: Core programming language.
    * **Streamlit**: Web deployment dashboard framework.
    * **Pandas & NumPy**: Data processing and matrix operations.
    * **Scikit-Learn**: Imputer fitting, standard scaling, OLS, Ridge, and Decision Tree regressions.
    * **Plotly**: Multi-theme interactive maps and charts.
    """)
    st.markdown('</div>', unsafe_allow_html=True)
