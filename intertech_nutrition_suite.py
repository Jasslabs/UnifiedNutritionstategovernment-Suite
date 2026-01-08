import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="Intertech Unified Nutrition Hub", page_icon="📈", layout="wide")

# --- 2. UNIVERSAL DATA LOADER ---
@st.cache_data
def load_all_data():
    files = {
        'Food_Costs': ('Food_Costs.csv', 'Total_Food_Cost'),
        'Rebates': ('Rebates_Received.csv', 'Rebates'),
        'Avg_Cost_Person': ('Average_Food_Cost_Per_Person.csv', 'Avg_Cost_Per_Person'),
        'Children': ('Children_Participating.csv', 'Children'),
        'Pregnant': ('Pregnant_Women_Participating.csv', 'Pregnant_Women'),
        'Postpartum': ('Postpartum_Women_Participating.csv', 'Postpartum_Women'),
        'Fully_Breastfed': ('Infants_Fully_Breastfed.csv', 'Fully_Breastfed'),
        'Partially_Breastfed': ('Infants_Partially_Breastfed.csv', 'Partially_Breastfed'),
        'Formula_Fed': ('Infants_Fully_Formula-fed.csv', 'Formula_Fed')
    }
    
    merged_df = None
    
    for key, (file, col_name) in files.items():
        raw = pd.read_csv(file)
        # Identify date columns (YYYY-MM-DD format in headers)
        date_cols = [c for c in raw.columns if '2015' in c or '2016' in c]
        
        long_df = raw.melt(
            id_vars=['State Agency or Indian Tribal Organization'],
            value_vars=date_cols,
            var_name='Date',
            value_name=col_name
        )
        long_df['Date'] = pd.to_datetime(long_df['Date'])
        
        if merged_df is None:
            merged_df = long_df
        else:
            merged_df = pd.merge(merged_df, long_df, on=['State Agency or Indian Tribal Organization', 'Date'], how='outer')
            
    # Load Admin Costs (Static/Cumulative)
    admin = pd.read_csv('Nut_Services_Admin_Costs.csv')
    return merged_df, admin

df, admin_data = load_all_data()

# --- 3. SIDEBAR ---
st.sidebar.title("Intertech ARD Systems")
st.sidebar.subheader("Executive Nutrition Suite")
st.sidebar.markdown("---")

states = sorted(df['State Agency or Indian Tribal Organization'].unique())
selected_state = st.sidebar.selectbox("Market/Entity", states, index=states.index("California") if "California" in states else 0)

state_df = df[df['State Agency or Indian Tribal Organization'] == selected_state].sort_values('Date')

# --- 4. PREDICTIVE ENGINE ---
def forecast_costs(data):
    # Train on Total Food Cost
    temp = data.dropna(subset=['Total_Food_Cost'])
    X = np.array(temp['Date'].map(pd.Timestamp.toordinal)).reshape(-1, 1)
    y = temp['Total_Food_Cost'].values
    
    model = LinearRegression().fit(X, y)
    
    last_date = temp['Date'].max()
    future_dates = [last_date + pd.DateOffset(months=i) for i in range(1, 13)]
    X_fut = np.array([d.toordinal() for d in future_dates]).reshape(-1, 1)
    preds = model.predict(X_fut)
    
    return future_dates, preds

fut_dates, fut_preds = forecast_costs(state_df)

# --- 5. MAIN DASHBOARD ---
st.title("🏛️ Unified Nutrition & Financial Hub")
st.markdown(f"**Strategic Analytics for {selected_state}** | Powered by Intertech AI")

# KPI Row
latest = state_df.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Monthly Cost", f"${latest['Total_Food_Cost']:,.0f}")
c2.metric("Total Enrollment", f"{int(latest['Children'] + latest['Pregnant_Women'] + latest['Postpartum_Women']):,}")
c3.metric("Rebate Efficiency", f"{(latest['Rebates']/latest['Total_Food_Cost']*100):.1f}%")
c4.metric("Avg Cost / Person", f"${latest['Avg_Cost_Per_Person']:,.2f}")

st.divider()

# TABS
t1, t2, t3 = st.tabs(["📊 Financials & Forecasts", "👥 Participation Mix", "🍼 Infant Nutrition"])

with t1:
    st.subheader("12-Month Expenditure Forecasting")
    fig_f = go.Figure()
    fig_f.add_trace(go.Scatter(x=state_df['Date'], y=state_df['Total_Food_Cost'], name="Historical Cost", line=dict(color='blue')))
    fig_f.add_trace(go.Scatter(x=fut_dates, y=fut_preds, name="Intertech AI Forecast", line=dict(color='red', dash='dash')))
    st.plotly_chart(fig_f, use_container_width=True)
    
    st.subheader("Cost vs Rebate Recovery")
    fig_reb = px.bar(state_df, x='Date', y=['Total_Food_Cost', 'Rebates'], barmode='group',
                     color_discrete_map={'Total_Food_Cost': '#34495e', 'Rebates': '#27ae60'})
    st.plotly_chart(fig_reb, use_container_width=True)

with t2:
    st.subheader("Enrollment Demographics")
    fig_dem = px.area(state_df, x='Date', y=['Children', 'Pregnant_Women', 'Postpartum_Women'],
                      title="Monthly Participation by Category", color_discrete_sequence=px.colors.qualitative.Safe)
    st.plotly_chart(fig_dem, use_container_width=True)

with t3:
    st.subheader("Infant Feeding Trends")
    fig_inf = px.line(state_df, x='Date', y=['Fully_Breastfed', 'Partially_Breastfed', 'Formula_Fed'],
                      title="Nutrition Standards Over Time", markers=True)
    st.plotly_chart(fig_inf, use_container_width=True)

# Admin Cost Section
st.divider()
admin_val = admin_data[admin_data['State Agency or Indian Tribal Organization'] == selected_state].iloc[:,1].values[0]
st.info(f"💡 **Operational Context:** For the current fiscal cycle, **{selected_state}** utilized **${admin_val:,.2f}** in Administrative & Nutrition Service funds.")

# --- FOOTER ---
st.sidebar.markdown("---")
st.sidebar.write("#intertechardsystems #jassim #roboverse")