# Interactive Anomaly Detection System

### An interactive web application for detecting anomalies in transactional data using the Isolation Forest algorithm, built with Streamlit, Scikit-learn, and Plotly.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python) ![Streamlit](https://img.shields.io/badge/Streamlit-1.50.0-orange?logo=streamlit) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7.2-blue?logo=scikit-learn) ![Plotly](https://img.shields.io/badge/Plotly-6.3.1-blue?logo=plotly)

## 🚀 Overview

This project demonstrates a senior-level approach to a critical unsupervised learning problem: **anomaly detection**. The application serves as an analytical tool for identifying suspicious patterns in large datasets, a common task in fields like financial fraud detection, system monitoring, and cybersecurity.

The tool uses the powerful **Isolation Forest** algorithm to flag unusual data points. The Streamlit interface allows users to interactively adjust the algorithm's sensitivity and instantly visualize the results. By reducing the high-dimensional feature space to 2D using **PCA**, the application provides an intuitive way to explore where the detected anomalies lie in relation to normal data points.

## ✨ Key Features & Techniques

*   **Unsupervised Anomaly Detection:** Implements the **Isolation Forest** algorithm, a modern and efficient method perfect for identifying outliers in high-dimensional datasets.
*   **Interactive Parameter Tuning:** The application features a sidebar control that allows the user to adjust the `contamination` hyperparameter in real-time. This provides direct control over the model's sensitivity and the number of anomalies detected.
*   **Dimensionality Reduction for Visualization (PCA):** Leverages **Principal Component Analysis (PCA)** to project the ~30-dimensional feature space into a 2D plane, enabling clear and intuitive visualization of the results.
*   **Advanced Interactive Visualization:** Uses the **Plotly** library to create dynamic scatter plots and histograms. Users can zoom, pan, and hover over data points to explore anomaly scores and their distribution.
*   **Performance on Imbalanced Data:** The project successfully tackles a real-world dataset with extreme class imbalance (less than 0.2% fraudulent transactions), showcasing a practical and valuable data science skill.
*   **Efficient Data Handling:** The large dataset is loaded and processed efficiently using Streamlit's caching mechanisms (`@st.cache_data`) to ensure a smooth user experience.

## 🛠️ How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/takzen/anomaly-detection-system.git
    cd anomaly-detection-system
    ```

2.  **Download the Dataset:**
    *   Download the "Credit Card Fraud Detection" dataset from [this official Kaggle link](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
    *   Create a `data/` folder in the project root.
    *   Unzip the downloaded file and place the `creditcard.csv` file inside the `data/` folder.

3.  **Create a virtual environment and install dependencies:**
    ```bash
    # Create and activate the virtual environment
    uv venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate

    # Install the required packages
    uv pip install -r requirements.txt
    ```

4.  **Run the Streamlit Application:**
    ```bash
    streamlit run app.py
    ```
    The application will open in your default web browser.

## 🖼️ Application Showcase

| 1. Interactive Control and Anomaly Scores | 2. 2D Visualization of Detected Anomalies |
| :---: | :---: |
| ![Controls and Anomaly Scores](images/01_controls_and_scores.png) | ![PCA Anomaly Visualization](images/02_pca_visualization.png) |
| *The user adjusts the detection sensitivity and analyzes the distribution of anomaly scores.* | *The PCA plot provides a clear visual representation of where the flagged anomalies lie within the overall data distribution.* |