import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import os
from datetime import datetime, timedelta
import time

# Page config
st.set_page_config(
    page_title="EcoPredict Dashboard",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# File paths
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'environment_data.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'ecopredict_model.pkl')

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df['Date'] = pd.to_datetime(df['Date'])
    return df

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

def simulate_real_time_data(model):
    base_temp = np.random.normal(28, 3)
    base_humidity = np.random.normal(65, 10)
    base_co2 = np.random.normal(420, 20)
    base_wind = np.random.normal(3.5, 0.5)
    
    temp = max(15, min(40, base_temp))
    humidity = max(30, min(90, base_humidity - (temp - 28) * 2))
    co2 = max(350, min(500, base_co2 + np.random.normal(0, 5)))
    wind = max(0.5, min(8, base_wind))
    
    if model:
        features = np.array([[temp, humidity, co2, wind]])
        pm25 = max(0, model.predict(features)[0])
    else:
        pm25 = max(0, 30 + temp * 1.2 + co2 * 0.05 - wind * 3 + np.random.normal(0, 5))
    
    return temp, humidity, co2, wind, pm25

def predict_future_trends(model, hours=24):
    future_data = []
    current_time = datetime.now()
    
    for i in range(hours):
        temp_trend = 28 + 5 * np.sin(i * np.pi / 12)
        humidity_trend = 65 + 10 * np.cos(i * np.pi / 12)
        co2_trend = 420 + i * 0.5
        wind_trend = 3.5 + 2 * np.sin(i * np.pi / 8)
        
        if model:
            features = np.array([[temp_trend, humidity_trend, co2_trend, wind_trend]])
            pm25_pred = max(0, model.predict(features)[0])
        else:
            pm25_pred = max(0, 30 + temp_trend * 1.2 + co2_trend * 0.05 - wind_trend * 3)
        
        future_data.append({
            'Time': current_time + timedelta(hours=i),
            'Temperature': temp_trend,
            'Humidity': humidity_trend,
            'CO2': co2_trend,
            'WindSpeed': wind_trend,
            'PM2.5': pm25_pred
        })
    
    return pd.DataFrame(future_data)

def get_air_quality_status(pm25):
    if pm25 < 50:
        return "Good", "green"
    elif pm25 < 100:
        return "Moderate", "orange"
    else:
        return "Unhealthy", "red"

def main():
    st.title("🌿 EcoPredict: Environmental Monitoring Dashboard")
    
    # Load data and model
    df = load_data()
    model = load_model()
    
    # Sidebar controls
    st.sidebar.header("Dashboard Controls")
    
    # Auto-refresh toggle
    auto_refresh = st.sidebar.checkbox("Auto Refresh (5 sec)", value=True)
    
    # Prediction hours slider
    pred_hours = st.sidebar.slider("Prediction Hours", 6, 48, 24)
    
    # Manual refresh button
    if st.sidebar.button("Refresh Data"):
        st.rerun()
    
    # Initialize session state for real-time data
    if 'real_time_data' not in st.session_state:
        st.session_state.real_time_data = {
            'Time': [],
            'Temperature': [],
            'Humidity': [],
            'CO2': [],
            'WindSpeed': [],
            'PM2.5': []
        }
    
    # Get current data
    temp, humidity, co2, wind, pm25 = simulate_real_time_data(model)
    current_time = datetime.now()
    
    # Update session state
    st.session_state.real_time_data['Time'].append(current_time)
    st.session_state.real_time_data['Temperature'].append(temp)
    st.session_state.real_time_data['Humidity'].append(humidity)
    st.session_state.real_time_data['CO2'].append(co2)
    st.session_state.real_time_data['WindSpeed'].append(wind)
    st.session_state.real_time_data['PM2.5'].append(pm25)
    
    # Keep only last 50 points
    for key in st.session_state.real_time_data:
        if len(st.session_state.real_time_data[key]) > 50:
            st.session_state.real_time_data[key] = st.session_state.real_time_data[key][-50:]
    
    # Current status metrics
    st.header("📊 Current Environmental Status")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("🌡️ Temperature", f"{temp:.1f}°C")
    
    with col2:
        st.metric("💧 Humidity", f"{humidity:.1f}%")
    
    with col3:
        st.metric("🌫️ CO2", f"{co2:.0f} ppm")
    
    with col4:
        st.metric("💨 Wind Speed", f"{wind:.1f} m/s")
    
    with col5:
        status, color = get_air_quality_status(pm25)
        st.metric("🌫️ PM2.5", f"{pm25:.1f} μg/m³", delta=status)
    
    # Real-time charts
    st.header("📈 Real-Time Environmental Trends")
    
    # Create real-time dataframe
    rt_df = pd.DataFrame(st.session_state.real_time_data)
    
    # Get future predictions
    future_df = predict_future_trends(model, pred_hours)
    
    # Temperature and PM2.5 trends
    col1, col2 = st.columns(2)
    
    with col1:
        fig_temp = go.Figure()
        fig_temp.add_trace(go.Scatter(
            x=rt_df['Time'], y=rt_df['Temperature'],
            mode='lines+markers', name='Current',
            line=dict(color='blue', width=3)
        ))
        fig_temp.add_trace(go.Scatter(
            x=future_df['Time'], y=future_df['Temperature'],
            mode='lines', name='Predicted',
            line=dict(color='blue', width=2, dash='dash')
        ))
        fig_temp.update_layout(
            title="Temperature Trend & Forecast",
            xaxis_title="Time",
            yaxis_title="Temperature (°C)",
            height=400
        )
        st.plotly_chart(fig_temp, use_container_width=True)
    
    with col2:
        fig_pm25 = go.Figure()
        fig_pm25.add_trace(go.Scatter(
            x=rt_df['Time'], y=rt_df['PM2.5'],
            mode='lines+markers', name='Current',
            line=dict(color='red', width=3)
        ))
        fig_pm25.add_trace(go.Scatter(
            x=future_df['Time'], y=future_df['PM2.5'],
            mode='lines', name='Predicted',
            line=dict(color='red', width=2, dash='dash')
        ))
        fig_pm25.add_hline(y=50, line_dash="dot", line_color="orange", annotation_text="Moderate")
        fig_pm25.add_hline(y=100, line_dash="dot", line_color="red", annotation_text="Unhealthy")
        fig_pm25.update_layout(
            title="PM2.5 Pollution Levels & Forecast",
            xaxis_title="Time",
            yaxis_title="PM2.5 (μg/m³)",
            height=400
        )
        st.plotly_chart(fig_pm25, use_container_width=True)
    
    # Humidity and CO2 combined chart
    fig_combined = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig_combined.add_trace(
        go.Scatter(x=rt_df['Time'], y=rt_df['Humidity'], name="Humidity", line=dict(color='green')),
        secondary_y=False,
    )
    
    fig_combined.add_trace(
        go.Scatter(x=rt_df['Time'], y=rt_df['CO2'], name="CO2", line=dict(color='brown')),
        secondary_y=True,
    )
    
    fig_combined.update_xaxes(title_text="Time")
    fig_combined.update_yaxes(title_text="Humidity (%)", secondary_y=False)
    fig_combined.update_yaxes(title_text="CO2 (ppm)", secondary_y=True)
    fig_combined.update_layout(title_text="Humidity & CO2 Levels", height=400)
    
    st.plotly_chart(fig_combined, use_container_width=True)
    
    # Prediction summary
    st.header("🔮 Environmental Forecast Summary")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"Next {pred_hours} Hours Forecast")
        st.write(f"**Temperature:** {future_df['Temperature'].min():.1f}°C - {future_df['Temperature'].max():.1f}°C")
        st.write(f"**Humidity:** {future_df['Humidity'].min():.1f}% - {future_df['Humidity'].max():.1f}%")
        st.write(f"**CO2:** {future_df['CO2'].min():.0f} - {future_df['CO2'].max():.0f} ppm")
        st.write(f"**PM2.5:** {future_df['PM2.5'].min():.1f} - {future_df['PM2.5'].max():.1f} μg/m³")
    
    with col2:
        avg_pm25 = future_df['PM2.5'].mean()
        forecast_status, forecast_color = get_air_quality_status(avg_pm25)
        
        st.subheader("Air Quality Forecast")
        st.markdown(f"**Status:** :{forecast_color}[{forecast_status}]")
        st.write(f"**Average PM2.5:** {avg_pm25:.1f} μg/m³")
        
        if forecast_status == "Good":
            st.success("Air quality is expected to remain good!")
        elif forecast_status == "Moderate":
            st.warning("Air quality may be moderate. Sensitive individuals should limit outdoor activities.")
        else:
            st.error("Air quality may be unhealthy. Avoid outdoor activities.")
    
    # Historical data section
    with st.expander("📊 Historical Data Analysis"):
        st.subheader("Historical Environmental Data")
        
        # Historical correlation heatmap
        corr_matrix = df[['Temperature', 'Humidity', 'CO2', 'WindSpeed', 'PM2.5']].corr()
        fig_heatmap = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                               title="Environmental Parameters Correlation")
        st.plotly_chart(fig_heatmap, use_container_width=True)
        
        # Historical trends
        fig_hist = px.line(df, x='Date', y=['Temperature', 'Humidity', 'CO2', 'PM2.5'],
                          title="Historical Environmental Trends")
        st.plotly_chart(fig_hist, use_container_width=True)
    
    # Model info
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Status")
    if model:
        st.sidebar.success("✅ ML Model Loaded")
    else:
        st.sidebar.warning("⚠️ Using Simulation")
    
    st.sidebar.markdown(f"**Last Update:** {current_time.strftime('%H:%M:%S')}")
    
    # Auto-refresh
    if auto_refresh:
        time.sleep(5)
        st.rerun()

if __name__ == "__main__":
    main()