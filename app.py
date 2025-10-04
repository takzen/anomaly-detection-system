# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

# --- Page Configuration ---
st.set_page_config(page_title="Anomaly Detection System", layout="wide")
st.title("🛡️ Interactive Anomaly Detection in Transactional Data")

# --- Load Data ---
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Loads the transaction data from a CSV file."""
    df = pd.read_csv(path)
    return df

try:
    df_raw = load_data("data/creditcard.csv")
except FileNotFoundError:
    st.error("Error: `data/creditcard.csv` not found. Please ensure the dataset is in the 'data' folder.")
    st.stop()

# --- Sidebar for Controls ---
st.sidebar.header("Detection Controls")
contamination_rate = st.sidebar.slider(
    "Contamination Rate (Sensitivity)",
    min_value=0.001,
    max_value=0.01, # Limiting to 1% to keep it focused on clear anomalies
    value=0.0017,
    step=0.0001,
    format="%.4f",
    help="The expected proportion of anomalies in the data. Higher values detect more anomalies."
)

# --- Data Preparation ---
# We use all features except 'Time' and 'Class'
features = df_raw.drop(['Time', 'Class'], axis=1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# --- Anomaly Detection with Isolation Forest ---
# Create and fit the model
model = IsolationForest(n_estimators=100, contamination=contamination_rate, random_state=42, n_jobs=-1)
df_raw['anomaly'] = model.fit_predict(X_scaled) # Use fit_predict for convenience
anomalies = df_raw[df_raw['anomaly'] == -1]

# Convert anomaly column for better plotting labels
df_raw['Status'] = np.where(df_raw['anomaly'] == -1, 'Anomaly', 'Normal')

# --- Main App Layout ---
st.header("Anomaly Detection Results")
col1, col2 = st.columns(2)
with col1:
    st.write(f"With a contamination rate of **{contamination_rate:.4f}**, the model identified **{len(anomalies)}** potential anomalies.")
    # Compare with ground truth if available
    if 'Class' in df_raw.columns:
        actual_frauds_detected = anomalies['Class'].sum()
        total_frauds = df_raw['Class'].sum()
        st.write(f"Out of these, **{actual_frauds_detected}** were actual fraudulent transactions.")
        if total_frauds > 0:
            detection_rate = (actual_frauds_detected / total_frauds) * 100
            st.metric(label="Fraud Detection Rate (Recall)", value=f"{detection_rate:.2f}%")

with col2:
    st.write("The distribution of anomaly scores from the model:")
    df_raw['anomaly_score'] = model.decision_function(X_scaled)
    fig_hist = px.histogram(df_raw, x='anomaly_score', color='Status',
                            color_discrete_map={'Normal': '#1f77b4', 'Anomaly': '#d62728'},
                            title="Distribution of Anomaly Scores")
    st.plotly_chart(fig_hist, use_container_width=True)


# --- Visualization of Anomalies (PCA) ---
st.header("Visualizing Anomalies in 2D (using PCA)")
st.write("The original ~30 features are reduced to 2 'Principal Components' to visualize the data.")

@st.cache_data
def run_pca(data):
    """Performs PCA and returns a DataFrame with 2 components."""
    pca = PCA(n_components=2)
    pca_components = pca.fit_transform(data)
    df_pca = pd.DataFrame(data=pca_components, columns=['PC 1', 'PC 2'])
    return df_pca

df_pca = run_pca(X_scaled)
df_pca['Status'] = df_raw['Status']

# Create an interactive scatter plot
fig_pca = px.scatter(
    df_pca,
    x='PC 1',
    y='PC 2',
    color='Status',
    color_discrete_map={'Normal': 'rgba(31, 119, 180, 0.3)', 'Anomaly': '#d62728'}, # Make normal points semi-transparent
    title="Detected Anomalies in 2D PCA Space",
    hover_data={'Status': True} # Add hover data
)
fig_pca.update_traces(marker=dict(size=5))
st.plotly_chart(fig_pca, use_container_width=True)


# --- Display Anomalies Table ---
st.subheader("Details of Detected Anomalies")
st.dataframe(anomalies)

# --- Initial Data Exploration (moved to an expander at the bottom) ---
with st.expander("Show Initial Data Overview"):
    st.write(f"The dataset contains **{df_raw.shape[0]:,}** transactions and **{df_raw.shape[1]-2}** features (after removing Status/anomaly).") # Adjust columns count
    st.dataframe(df_raw.drop(['anomaly', 'Status', 'anomaly_score'], axis=1).head())