import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

# ==========================================
# 1. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="TCS Q4 Results Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 TCS Fourth Quarter Results Prediction")
st.subheader("Machine Learning Based Financial Forecasting")

st.markdown("""
This application uses historical TCS quarterly financial data
to predict fourth-quarter revenue and net profit using
Random Forest Regression.
""")

st.info(
    "All financial figures are in ₹ crore. "
    "This is an educational prediction system, not an official TCS forecast."
)

# ==========================================
# 2. LOAD CSV DATASET
# ==========================================

st.header("1. Historical Financial Dataset")

DATA_PATH = Path(__file__).parent / "data" / "tcs_three_quarters_sample_data.csv"

if not DATA_PATH.exists():
    st.error(
        "Dataset not found! Please place "
        "tcs_three_quarters_sample_data.csv inside the data folder."
    )
    st.stop()

df = pd.read_csv(DATA_PATH)

required_columns = [
    "Quarter",
    "Year",
    "Quarter_Number",
    "Revenue",
    "Net_Profit"
]

if not all(column in df.columns for column in required_columns):
    st.error(
        "CSV file has incorrect columns. "
        "Please check the dataset format."
    )
    st.stop()

# ==========================================
# 3. DATA PREPROCESSING
# ==========================================

df = df[required_columns].copy()

for column in [
    "Year",
    "Quarter_Number",
    "Revenue",
    "Net_Profit"
]:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

df.dropna(inplace=True)

df = df[
    (df["Quarter_Number"].between(1, 4)) &
    (df["Revenue"] > 0) &
    (df["Net_Profit"] > 0)
]

df["Year"] = df["Year"].astype(int)
df["Quarter_Number"] = df["Quarter_Number"].astype(int)

df = df.sort_values(
    ["Year", "Quarter_Number"]
).reset_index(drop=True)

if len(df) < 6:
    st.error(
        "At least 6 valid quarterly records are required "
        "for this demonstration."
    )
    st.stop()

if df.duplicated(
    subset=["Year", "Quarter_Number"]
).any():
    st.error(
        "Duplicate year and quarter combinations found in CSV."
    )
    st.stop()

st.success("CSV dataset loaded and preprocessed successfully!")

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True
)

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric(
    "Latest Revenue",
    f"₹{df.iloc[-1]['Revenue']:,.0f} Cr"
)
col3.metric(
    "Latest Net Profit",
    f"₹{df.iloc[-1]['Net_Profit']:,.0f} Cr"
)

# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================

st.header("2. Feature Engineering")

# The previous quarter's revenue and profit
# are used to predict the next quarter.

df["Previous_Revenue"] = df["Revenue"].shift(1)
df["Previous_Profit"] = df["Net_Profit"].shift(1)

ml_data = df.dropna().copy()

features = [
    "Year",
    "Quarter_Number",
    "Previous_Revenue",
    "Previous_Profit"
]

X = ml_data[features]

y_revenue = ml_data["Revenue"]
y_profit = ml_data["Net_Profit"]

st.write("Machine learning input features:")
st.write(features)

with st.expander("View processed training dataset"):
    st.dataframe(
        ml_data,
        use_container_width=True
    )

# ==========================================
# 5. TRAIN RANDOM FOREST MODELS
# ==========================================

st.header("3. Machine Learning Model Training")

revenue_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=3,
    random_state=42
)

profit_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=3,
    random_state=42
)

revenue_model.fit(X, y_revenue)
profit_model.fit(X, y_profit)

st.success("Random Forest models trained successfully!")

# ==========================================
# 6. MODEL EVALUATION
# ==========================================

st.header("4. Model Evaluation")

if len(X) >= 5:

    tscv = TimeSeriesSplit(n_splits=3)

    revenue_scores = cross_val_score(
        RandomForestRegressor(
            n_estimators=200,
            max_depth=3,
            random_state=42
        ),
        X,
        y_revenue,
        cv=tscv,
        scoring="neg_mean_absolute_error"
    )

    profit_scores = cross_val_score(
        RandomForestRegressor(
            n_estimators=200,
            max_depth=3,
            random_state=42
        ),
        X,
        y_profit,
        cv=tscv,
        scoring="neg_mean_absolute_error"
    )

    revenue_mae = abs(revenue_scores.mean())
    profit_mae = abs(profit_scores.mean())

    col1, col2 = st.columns(2)

    col1.metric(
        "Revenue MAE",
        f"₹{revenue_mae:,.2f} Cr"
    )

    col2.metric(
        "Net Profit MAE",
        f"₹{profit_mae:,.2f} Cr"
    )

    st.caption(
        "MAE is the mean absolute error from chronological "
        "cross-validation. Lower values indicate smaller "
        "historical validation errors."
    )

else:
    st.warning(
        "Not enough records for time-series cross-validation."
    )

st.warning(
    "The sample dataset is very small. Model evaluation "
    "and future predictions are experimental and may be unreliable."
)

# ==========================================
# 7. PREDICT FOURTH QUARTER
# ==========================================

st.header("5. TCS Fourth Quarter Prediction")

latest = df.iloc[-1]

# The next quarter after Q3 is Q4.
if latest["Quarter_Number"] != 3:
    st.warning(
        "The latest dataset record is not Q3. "
        "The application will predict the next sequential quarter."
    )

next_quarter = int(latest["Quarter_Number"]) + 1

if next_quarter > 4:
    next_quarter = 1
    prediction_year = int(latest["Year"]) + 1
else:
    prediction_year = int(latest["Year"])

prediction_input = pd.DataFrame([{
    "Year": prediction_year,
    "Quarter_Number": next_quarter,
    "Previous_Revenue": latest["Revenue"],
    "Previous_Profit": latest["Net_Profit"]
}])[features]

predicted_revenue = revenue_model.predict(
    prediction_input
)[0]

predicted_profit = profit_model.predict(
    prediction_input
)[0]

st.subheader(
    f"Predicted Q{next_quarter} Results – FY {prediction_year}"
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Predicted Revenue",
        f"₹{predicted_revenue:,.2f} Cr"
    )

with col2:
    st.metric(
        "Predicted Net Profit",
        f"₹{predicted_profit:,.2f} Cr"
    )

st.success("Quarterly prediction generated successfully!")

# ==========================================
# 8. HISTORICAL REVENUE GRAPH
# ==========================================

st.header("6. Financial Performance Visualization")

st.subheader("TCS Quarterly Revenue")

fig1, ax1 = plt.subplots(figsize=(11, 5))

ax1.plot(
    df["Quarter"],
    df["Revenue"],
    marker="o",
    label="Actual Revenue"
)

ax1.set_xlabel("Quarter")
ax1.set_ylabel("Revenue (₹ crore)")
ax1.set_title("TCS Quarterly Revenue Trend")
ax1.tick_params(axis="x", rotation=45)
ax1.grid(True)
ax1.legend()

st.pyplot(fig1)
plt.close(fig1)

# ==========================================
# 9. HISTORICAL NET PROFIT GRAPH
# ==========================================

st.subheader("TCS Quarterly Net Profit")

fig2, ax2 = plt.subplots(figsize=(11, 5))

ax2.plot(
    df["Quarter"],
    df["Net_Profit"],
    marker="o",
    label="Actual Net Profit"
)

ax2.set_xlabel("Quarter")
ax2.set_ylabel("Net Profit (₹ crore)")
ax2.set_title("TCS Quarterly Net Profit Trend")
ax2.tick_params(axis="x", rotation=45)
ax2.grid(True)
ax2.legend()

st.pyplot(fig2)
plt.close(fig2)

# ==========================================
# 10. ACTUAL VS PREDICTED VISUALIZATION
# ==========================================

st.header("7. Actual vs Predicted Results")

comparison = pd.DataFrame({
    "Financial Metric": [
        "Revenue",
        "Net Profit"
    ],
    "Predicted Amount (₹ Cr)": [
        round(predicted_revenue, 2),
        round(predicted_profit, 2)
    ]
})

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

# ==========================================
# 11. CUSTOM USER PREDICTION
# ==========================================

st.header("8. Custom Financial Prediction")

st.write(
    "Enter your own previous-quarter financial values "
    "to experiment with the trained models."
)

with st.form("custom_prediction_form"):

    custom_revenue = st.number_input(
        "Previous Quarter Revenue (₹ crore)",
        min_value=1.0,
        value=float(latest["Revenue"])
    )

    custom_profit = st.number_input(
        "Previous Quarter Net Profit (₹ crore)",
        min_value=1.0,
        value=float(latest["Net_Profit"])
    )

    custom_year = st.number_input(
        "Prediction Year",
        min_value=2000,
        max_value=2100,
        value=prediction_year,
        step=1
    )

    custom_quarter = st.selectbox(
        "Prediction Quarter",
        [1, 2, 3, 4],
        index=next_quarter - 1
    )

    submit = st.form_submit_button(
        "Predict Financial Results"
    )

if submit:

    custom_input = pd.DataFrame([{
        "Year": custom_year,
        "Quarter_Number": custom_quarter,
        "Previous_Revenue": custom_revenue,
        "Previous_Profit": custom_profit
    }])[features]

    custom_revenue_prediction = revenue_model.predict(
        custom_input
    )[0]

    custom_profit_prediction = profit_model.predict(
        custom_input
    )[0]

    st.success("Custom prediction completed!")

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Revenue",
        f"₹{custom_revenue_prediction:,.2f} Cr"
    )

    col2.metric(
        "Predicted Net Profit",
        f"₹{custom_profit_prediction:,.2f} Cr"
    )

# ==========================================
# 12. DOWNLOAD DATASET
# ==========================================

st.header("9. Download Financial Dataset")

csv_data = df[
    required_columns
].to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download TCS Dataset CSV",
    data=csv_data,
    file_name="tcs_financial_dataset.csv",
    mime="text/csv"
)

# ==========================================
# 13. PROJECT INFORMATION
# ==========================================

st.divider()

st.subheader("About This Project")

st.write("""
This project demonstrates the application of machine learning
in financial forecasting.

It uses historical quarterly TCS revenue and net profit data
to train Random Forest Regression models and estimate
the next quarter's financial performance.
""")

st.markdown("""
**Technologies Used:**
- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest Regression
- Matplotlib
- Streamlit
""")

st.caption(
    "TCS Q4 Financial Prediction | Academic Machine Learning Project"
)

st.caption(
    "Predictions are experimental estimates and are not official "
    "TCS financial results or investment recommendations."
)
