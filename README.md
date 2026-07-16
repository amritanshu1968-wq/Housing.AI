# House Price Prediction Dashboard 🏠🌓📊

An industry-grade, end-to-end Machine Learning web application designed to analyze California real estate valuation trends and predict property valuations. 

Built with modular Python code, Scikit-Learn pipelines, interactive Plotly visualizations, and a custom Streamlit interface equipped with a **dynamic Light/Dark Theme toggle**.

---

## 📂 Project Architecture

```
HousePricePrediction/
│
├── app.py                  # Main Streamlit Dashboard (Routing, UI, Themes, Pages)
├── train_model.py          # ML training pipeline script (Fits multiple models & saves pickles)
├── housing.csv             # California Housing Dataset (fetched from public source)
├── model.pkl               # Pickled Linear Regression model (OLS)
├── model_ridge.pkl         # Pickled Ridge Regression model (L2)
├── model_dt.pkl            # Pickled Decision Tree Regressor model
├── scaler.pkl              # Pickled StandardScaler (+ SimpleImputer)
├── encoder.pkl             # Pickled OneHotEncoder
├── requirements.txt        # Project python package dependencies
├── README.md               # Project documentation
│
├── utils/
│   ├── preprocess.py       # Data cleaning, imputer fitting, scaling, & encoding
│   ├── prediction.py       # ML prediction loaders & local explanations
│   └── visualization.py    # Custom Plotly chart engines (Theme-aware)
│
├── images/                 # App assets & screenshots
│
└── notebooks/
    └── EDA.ipynb           # Jupyter notebook for exploratory data analysis
```

---

## 🌟 Key Features

1. **🌓 Dual-Theme Support**:
   - Swap the entire dashboard interface between **Dark Theme** and **Light Theme** via a sidebar dropdown.
   - Page backgrounds, text weights, card borders, and Plotly templates update instantly.
2. **🤖 Multi-Model Training & Evaluation**:
   - Trains three distinct regressors: Ordinary Least Squares (OLS), L2 Regularized Ridge Regression, and a Decision Tree Regressor.
   - Interactive model performance comparisons on the Evaluation page showing $R^2$, Adj $R^2$, MAE, and RMSE side-by-side.
3. **🔍 Explainable AI (Local Contributions)**:
   - Evaluates and plots the exact positive (green) and negative (red) dollar contributions of each feature to the predicted price (available for OLS & Ridge).
4. **📈 What-If Sensitivity Analysis**:
   - Interactive line chart mapping the sensitivity of property valuations relative to shifts in neighborhood median household income.
5. **📍 City Location Presets**:
   - Dropdown list of major California cities (San Francisco, Los Angeles, San Diego, Sacramento, Fresno) to automatically populate Latitude and Longitude coordinates.
6. **📂 Batch Predict Uploads**:
   - Upload custom CSV files to run bulk house valuations using any of the three models. Download output CSVs with predicted price columns attached.
7. **📊 Rich Data Explorations**:
   - Multi-tab Plotly visualizations including Target Histograms, Geography Maps, Distribution histograms, box plots, correlation heatmaps, and pair plot matrices.

---

## 🚀 Installation & Setup

### 📋 Prerequisites
Ensure you have Python 3.8+ installed.

### 🛠️ Local Configuration
1. Clone the repository and navigate to the project directory:
   ```bash
   git clone <repository_url>
   cd HousePricePrediction
   ```

2. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # On Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Train the ML models:
   ```bash
   python train_model.py
   ```

5. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```

---

## ⚙️ Model Performance Summary

The trained models achieved the following metrics on the 20% test split:

| Model Name | $R^2$ Score | Adjusted $R^2$ | MAE | RMSE |
|---|---|---|---|---|
| **OLS Linear Regression** | `0.6293` | `0.6281` | `$50,539.97` | `$69,698.37` |
| **Ridge Regression (L2)** | `0.6292` | `0.6280` | `$50,546.60` | `$69,705.74` |
| **Decision Tree (Depth 8)** | **`0.7021`** | **`0.7012`** | **`$42,767.47`** | **`$62,480.23`** |

> **Analysis**: The Decision Tree Regressor performs best as it captures the localized spatial relationships between latitude and longitude coordinates.

---

## 📐 Mathematical Formulation

### 1. Regression Equation (Linear)
$$\text{median\_house\_value} = \theta_0 + \theta_1 x_1 + \dots + \theta_n x_n + \epsilon$$

### 2. Ridge Regularization Cost Function
$$J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} \left( h_\theta(x^{(i)}) - y^{(i)} \right)^2 + \lambda \sum_{j=1}^{n} \theta_j^2$$

---

## 📈 Future Improvements
- **Ensemble Tree Models**: Train Gradient Boosted Trees (XGBoost/LightGBM) to exceed the `0.70` R² limit.
- **Dynamic Leaflet Maps**: Use Pydeck or Mapbox to enable manual pin drops on interactive maps to select coordinates.
- **AutoML Pipelines**: Let users optimize hyperparameters (like Ridge alpha or Decision Tree depth) dynamically from the UI.
