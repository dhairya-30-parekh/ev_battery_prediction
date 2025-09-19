import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns


# ---- Load Dataset ----
@st.cache_data
def load_data():
    df = pd.read_csv("battery_dataset_engineered_expanded.csv")
    # Add interaction feature
    df['age_kms_interaction'] = df['vehicle_age'] * df['kms driven']
    # Simulate older batteries to increase vehicle_age variance
    df_sim = df.copy()
    df_sim['vehicle_age'] += np.random.uniform(1, 5, len(df_sim))  # Add 1–5 years
    df_sim['State of Health (SOH)'] *= (1 - 0.015 * df_sim['vehicle_age'])  # ~1.5%/year SOH loss
    df_sim['Remaining Useful Life (RUL)'] *= (1 - 0.015 * df_sim['vehicle_age'])  # Adjust RUL
    df = pd.concat([df, df_sim])
    return df


df = load_data()

# ---- Features & Targets ----
feature_columns = ['kms driven', 'vehicle_age', 'avg_temp', 'cycle', 'age_kms_interaction']
X = df[feature_columns]
y_soh = df['State of Health (SOH)']
y_rul = df['Remaining Useful Life (RUL)']

# ---- Scale Features ----
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ---- Train RandomForest for SOH ----
def train_rf_soh(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred),
        "y_test": y_test,
        "y_pred": y_pred,
        "feature_importance": pd.Series(rf.feature_importances_, index=feature_columns).to_dict()
    }
    return rf, metrics


# ---- Train RandomForest for RUL ----
def train_rf_rul(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=300, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred),
        "y_test": y_test,
        "y_pred": y_pred,
        "feature_importance": pd.Series(rf.feature_importances_, index=feature_columns).to_dict()
    }
    return rf, metrics


# ---- Train Models ----
soh_model, soh_metrics = train_rf_soh(X_scaled, y_soh)
rul_model, rul_metrics = train_rf_rul(X_scaled, y_rul)

# ---- Streamlit UI ----
st.title("🔋 EV Battery Health & Life Predictor")

# User Input Form
st.header("Enter Battery Parameters")
with st.form("user_input_form"):
    kms = st.number_input("Kms Driven:", min_value=0, value=20000, step=1000)
    age = st.number_input("Vehicle Age (years):", min_value=0.0, value=3.0, step=0.5)
    avg_temp = st.number_input("Avg Climate Temperature (°C):", min_value=-20, max_value=60, value=30, step=1)
    submitted = st.form_submit_button("Predict")

if submitted:
    # Estimate cycle from kms driven (based on B5: 200 km/cycle)
    estimated_cycle = kms / 200.0 if kms > 0 else 1.0
    # Prepare input
    user_input = np.array([[kms, age, avg_temp, estimated_cycle, kms * age]])
    user_input_scaled = scaler.transform(user_input)

    # Predictions
    predicted_soh = soh_model.predict(user_input_scaled)[0]
    predicted_rul = rul_model.predict(user_input_scaled)[0]

    # Display results
    st.subheader("📊 Predictions")
    st.success(f"⚡ Estimated SOH: **{predicted_soh:.2f}%**")
    st.success(f"🔋 Estimated RUL: **{predicted_rul:.2f} cycles**")

    # Conservation tips
    st.subheader("💡 Battery Conservation Tips")
    if predicted_rul < 500:
        st.warning("""
        ⚠️ Battery nearing end of life. Suggestions:
        - Maintain 20%-80% charge.
        - Use slow charging.
        - Avoid extreme temperatures.
        - Minimize high-load usage.
        """)
    elif predicted_rul < 1500:
        st.info("""
        🔧 Battery moderately used. Suggestions:
        - Avoid deep discharges.
        - Charge at 15–25°C.
        - Reduce high-speed driving.
        """)
    else:
        st.success("""
        ✅ Battery healthy. Tips:
        - Follow 20%-80% charge cycles.
        - Avoid extreme temperatures.
        - Use standard charging.
        """)

# ---- Dashboard: Visualizations ----
st.sidebar.header("📈 Dashboard Controls")

# Correlation Heatmap
if st.sidebar.button("Show Feature Correlations"):
    st.subheader("Feature Correlations with SOH and RUL")
    corr = df[feature_columns + ['State of Health (SOH)', 'Remaining Useful Life (RUL)']].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax, vmin=-1, vmax=1)
    st.pyplot(fig)

# Prediction vs Actual Scatter Plots
if st.sidebar.button("Show Prediction vs Actual"):
    st.subheader("Prediction vs Actual")
    col1, col2 = st.columns(2)

    with col1:
        st.write("SOH: Predicted vs Actual")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(soh_metrics['y_test'], soh_metrics['y_pred'], alpha=0.5)
        ax.plot([min(soh_metrics['y_test']), max(soh_metrics['y_test'])],
                [min(soh_metrics['y_test']), max(soh_metrics['y_test'])], 'r--')
        ax.set_xlabel('Actual SOH (%)')
        ax.set_ylabel('Predicted SOH (%)')
        st.pyplot(fig)

    with col2:
        st.write("RUL: Predicted vs Actual")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(rul_metrics['y_test'], rul_metrics['y_pred'], alpha=0.5)
        ax.plot([min(rul_metrics['y_test']), max(rul_metrics['y_test'])],
                [min(rul_metrics['y_test']), max(rul_metrics['y_test'])], 'r--')
        ax.set_xlabel('Actual RUL (cycles)')
        ax.set_ylabel('Predicted RUL (cycles)')
        st.pyplot(fig)

# Feature Importance Bar Plot
if st.sidebar.button("Show Feature Importance"):
    st.subheader("Feature Importance")
    col1, col2 = st.columns(2)

    with col1:
        st.write("SOH Model")
        fig, ax = plt.subplots(figsize=(6, 4))
        importance = pd.Series(soh_metrics['feature_importance'])
        importance.sort_values().plot.barh(ax=ax, color='skyblue')
        ax.set_xlabel('Importance')
        st.pyplot(fig)

    with col2:
        st.write("RUL Model")
        fig, ax = plt.subplots(figsize=(6, 4))
        importance = pd.Series(rul_metrics['feature_importance'])
        importance.sort_values().plot.barh(ax=ax, color='lightgreen')
        ax.set_xlabel('Importance')
        st.pyplot(fig)

# Prediction Trend Plot
if st.sidebar.button("Show Prediction Trends"):
    st.subheader("Prediction Trends over Kms Driven")
    kms_range = np.linspace(0, max(df['kms driven']), 50)
    trend_inputs = np.array([[kms, age, avg_temp, kms / 200.0, kms * age] for kms in kms_range])
    trend_inputs_scaled = scaler.transform(trend_inputs)

    soh_trend = soh_model.predict(trend_inputs_scaled)
    rul_trend = rul_model.predict(trend_inputs_scaled)

    col1, col2 = st.columns(2)

    with col1:
        st.write("SOH Trend")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(kms_range, soh_trend, label='Predicted SOH', color='blue')
        ax.set_xlabel('Kms Driven')
        ax.set_ylabel('SOH (%)')
        ax.legend()
        st.pyplot(fig)

    with col2:
        st.write("RUL Trend")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(kms_range, rul_trend, label='Predicted RUL', color='green')
        ax.set_xlabel('Kms Driven')
        ax.set_ylabel('RUL (cycles)')
        ax.legend()
        st.pyplot(fig)

# ---- Model Performance ----
st.sidebar.header("📈 Model Performance")
st.sidebar.subheader("SOH Model (RandomForest)")
st.sidebar.write(f"MAE: {soh_metrics['MAE']:.3f}%")
st.sidebar.write(f"RMSE: {soh_metrics['RMSE']:.3f}%")
st.sidebar.write(f"R²: {soh_metrics['R2']:.3f}")

st.sidebar.subheader("RUL Model (RandomForest)")
st.sidebar.write(f"MAE: {rul_metrics['MAE']:.3f} cycles")
st.sidebar.write(f"RMSE: {rul_metrics['RMSE']:.3f} cycles")
st.sidebar.write(f"R²: {rul_metrics['R2']:.3f}")
