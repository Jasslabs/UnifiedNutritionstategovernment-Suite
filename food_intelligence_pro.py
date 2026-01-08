import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="Intertech Food Intelligence", page_icon="🥗", layout="wide")

# --- 2. DATA LOADING ENGINE ---
@st.cache_data
def load_and_clean(file_name, value_name):
    df = pd.read_csv(file_name)
    # Melting to long format for time-series analysis
    id_vars = ['State Agency or Indian Tribal Organization']
    # Filter out the 'Cumulative/Average' columns for plotting
    date_cols = [c for c in df.columns if '2015' in c or '2016' in c]
    df_long = df.melt(id_vars=id_vars, value_vars=date_cols, 
                      var_name='Date', value_name=value_name)
    df_long['Date'] = pd.to_datetime(df_long['Date'])
    return df_long

# Load core datasets
try:
    food_costs = load_and_clean('Food_Costs.csv', 'Total_Food_Cost')
    children = load_and_clean('Children_Participating.csv', 'Children_Count')
    breastfed = load_and_clean('Infants_Fully_Breastfed.csv', 'Fully_Breastfed')
    formula = load_and_clean('Infants_Fully_Formula-fed.csv', 'Formula_Fed')
    
    # Merge for a master view
    master_df = food_costs.merge(children, on=['State Agency or Indian Tribal Organization', 'Date'])
    master_df = master_df.merge(breastfed, on=['State Agency or Indian Tribal Organization', 'Date'])
    master_df = master_df.merge(formula, on=['State Agency or Indian Tribal Organization', 'Date'])
except Exception as e:
    st.error(f"Missing files or data mismatch: {e}")
    st.stop()

# --- 3. SIDEBAR BRANDING ---
st.sidebar.title("Intertech ARD Systems")
st.sidebar.subheader("Nutrition Analytics Portal")
st.sidebar.markdown("---")

states = sorted(master_df['State Agency or Indian Tribal Organization'].unique())
selected_state = st.sidebar.selectbox("Select State/Organization", states, index=states.index("California") if "California" in states else 0)

# Filter data
state_df = master_df[master_df['State Agency or Indian Tribal Organization'] == selected_state].sort_values('Date')

# --- 4. MAIN DASHBOARD ---
st.title("🥗 Global Food & Nutrition Intelligence")
st.markdown(f"### Reporting for: **{selected_state}**")
st.write("Cross-dataset analysis of participation, costs, and nutrition standards.")

# KPI Metrics
kpi1, kpi2, kpi3 = st.columns(3)
latest_data = state_df.iloc[-1]
kpi1.metric("Latest Monthly Food Cost", f"${latest_data['Total_Food_Cost']:,.2f}")
kpi2.metric("Children Participating", f"{int(latest_data['Children_Count']):,}")
kpi3.metric("Breastfeeding Rate (Full)", f"{(latest_data['Fully_Breastfed']/(latest_data['Fully_Breastfed']+latest_data['Formula_Fed'])*100):.1f}%")

st.divider()

# --- 5. ANALYTICS TABS ---
tab1, tab2, tab3 = st.tabs(["💰 Financial Trends", "👶 Infant Nutrition", "🗺️ National Comparison"])

with tab1:
    st.subheader("Food Expenditure vs. Participation")
    # Dual axis chart or scatter
    fig_fin = px.line(state_df, x='Date', y=['Total_Food_Cost', 'Children_Count'], 
                      title="Correlation: Expenditure and Enrollment",
                      labels={'value': 'Count/Cost', 'variable': 'Metric'})
    st.plotly_chart(fig_fin, use_container_width=True)

with tab2:
    st.subheader("Feeding Method Distribution")
    # Comparison of Breastfed vs Formula
    nutrition_melt = state_df.melt(id_vars='Date', value_vars=['Fully_Breastfed', 'Formula_Fed'], 
                                   var_name='Feeding_Method', value_name='Count')
    fig_nut = px.area(nutrition_melt, x='Date', y='Count', color='Feeding_Method',
                      title="Trends in Infant Nutrition Choice",
                      color_discrete_sequence=['#2ecc71', '#e74c3c'])
    st.plotly_chart(fig_nut, use_container_width=True)
    

with tab3:
    st.subheader("National Benchmarking")
    # Comparing all states for the most recent month
    latest_month = master_df['Date'].max()
    national_latest = master_df[master_df['Date'] == latest_month]
    
    comp_metric = st.selectbox("Compare States By:", ['Total_Food_Cost', 'Children_Count', 'Fully_Breastfed'])
    
    fig_nat = px.bar(national_latest.sort_values(comp_metric, ascending=False).head(15), 
                     x=comp_metric, y='State Agency or Indian Tribal Organization', 
                     orientation='h', title=f"Top 15 Organizations by {comp_metric}",
                     color=comp_metric, color_continuous_scale='Viridis')
    st.plotly_chart(fig_nat, use_container_width=True)

# --- 6. ADMIN COSTS (Separate File) ---
st.divider()
st.subheader("🏢 Administrative & Service Costs")
admin_df = pd.read_csv('Nut_Services_Admin_Costs.csv')
admin_val_col = admin_df.columns[1] # The 'Cumulative Cost' column
state_admin = admin_df[admin_df['State Agency or Indian Tribal Organization'] == selected_state]

if not state_admin.empty:
    admin_cost = state_admin[admin_val_col].values[0]
    st.info(f"The cumulative Nutrition Services & Administrative cost for **{selected_state}** is **${admin_cost:,.2f}**.")
    
    # Pie chart for national admin cost distribution
    fig_pie = px.pie(admin_df.head(10), values=admin_val_col, names='State Agency or Indian Tribal Organization',
                     title="National Admin Cost Distribution (Top 10)")
    st.plotly_chart(fig_pie, use_container_width=True)

# --- FOOTER ---
st.sidebar.markdown("---")
st.sidebar.write("**Intertech ARD Systems**")
st.sidebar.write("#intertechardsystems #jassim #roboverse")