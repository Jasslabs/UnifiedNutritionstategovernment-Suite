import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from datetime import timedelta

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="Intertech Food Forecaster", page_icon="🔮", layout="wide")

# --- 2. DATA PROCESSING ENGINE ---
@st.cache_data
def load_and_prep_data():
    # Primary dataset for forecasting
    df_costs = pd.read_csv('Food_Costs.csv')
    
    # Identify date columns (exclude the 'Cumulative Cost' and Index columns)
    date_cols = [c for c in df_costs.columns if '2015' in c or '2016' in c]
    
    # Melting for time-series
    df_long = df_costs.melt(
        id_vars=['State Agency or Indian Tribal Organization'], 
        value_vars=date_cols, 
        var_name='Date', 
        value_name='Monthly_Cost'
    )
    df_long['Date'] = pd.to_datetime(df_long['Date'])
    return df_long, date_cols

df, date_columns = load_and_prep_data()

# --- 3. SIDEBAR BRANDING & SELECTION ---
st.sidebar.image("https://via.placeholder.com/200x60?text=INTERTECH+AI", use_column_width=True)
st.sidebar.title("Forecasting Control")
st.sidebar.info("Using Linear Regression to project 12-month expenditure trends.")

all_states = sorted(df['State Agency or Indian Tribal Organization'].unique())
selected_state = st.sidebar.selectbox("Select Organization", all_states, index=all_states.index("California") if "California" in all_states else 0)

# --- 4. PREDICTIVE MODELING ENGINE ---
def generate_forecast(state_name):
    state_data = df[df['State Agency or Indian Tribal Organization'] == state_name].sort_values('Date')
    
    # Prepare X (Time as ordinal) and y (Cost)
    X = np.array(state_data['Date'].map(pd.Timestamp.toordinal)).reshape(-1, 1)
    y = state_data['Monthly_Cost'].values
    
    # Train Model
    model = LinearRegression()
    model.fit(X, y)
    
    # Generate future dates (Next 12 Months)
    last_date = state_data['Date'].max()
    future_dates = [last_date + pd.DateOffset(months=i) for i in range(1, 13)]
    X_future = np.array([d.toordinal() for d in future_dates]).reshape(-1, 1)
    
    # Predict
    predictions = model.predict(X_future)
    
    return state_data, future_dates, predictions

hist_data, fut_dates, fut_preds = generate_forecast(selected_state)

# --- 5. DASHBOARD LAYOUT ---
st.title("🔮 Food Expenditure Predictive Forecaster")
st.markdown(f"### Entity: **{selected_state}** | Powered by **Intertech ARD Systems**")

# Metric Comparison
current_avg = hist_data['Monthly_Cost'].mean()
forecast_avg = fut_preds.mean()
delta = ((forecast_avg - current_avg) / current_avg) * 100

m1, m2, m3 = st.columns(3)
m1.metric("Historical Avg Monthly Cost", f"${current_avg:,.2f}")
m2.metric("Projected Avg Monthly Cost", f"${forecast_avg:,.2f}")
m3.metric("Projected Trend", f"{delta:+.2f}%", delta_color="inverse")

st.divider()

# --- 6. VISUALIZATION ---
st.subheader("Historical vs. Predicted Expenditure (Next 12 Months)")

fig = go.Figure()

# Historical Line
fig.add_trace(go.Scatter(
    x=hist_data['Date'], y=hist_data['Monthly_Cost'],
    mode='lines+markers', name='Historical Data',
    line=dict(color='#2c3e50', width=3)
))

# Forecast Line
fig.add_trace(go.Scatter(
    x=fut_dates, y=fut_preds,
    mode='lines+markers', name='Intertech AI Forecast',
    line=dict(color='#e74c3c', width=3, dash='dash')
))

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Total Food Cost ($)",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig, use_container_width=True)

# --- 7. DATA BREAKDOWN ---
col_left, col_right = st.columns(2)

with col_left:
    st.write("📋 **Forecasted Values Table**")
    forecast_table = pd.DataFrame({
        'Month': [d.strftime('%B %Y') for d in fut_dates],
        'Predicted Cost': [f"${p:,.2f}" for p in fut_preds]
    })
    st.dataframe(forecast_table, use_container_width=True)

with col_right:
    st.info("""
    **Intelligence Insights:**
    * The dashed red line represents the **Intertech AI Projections** based on 2015-2016 fiscal momentum.
    * Significant upward or downward slopes indicate a shift in program enrollment or food price inflation.
    * Use these figures for **Budgetary Appropriation Requests** for the upcoming fiscal year.
    """)

# --- FOOTER ---
st.sidebar.markdown("---")
st.sidebar.write("**Intertech ARD Systems**")
st.sidebar.write("#intertechardsystems #jassim #roboverse")
