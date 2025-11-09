import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import joblib
import numpy as np
import os
from datetime import datetime, timedelta
import time
from matplotlib.patches import Rectangle

# File paths
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'environment_data.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'ecopredict_model.pkl')

class EcoPredictDashboard:
    def __init__(self):
        self.df = pd.read_csv(DATA_PATH)
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.model = None
        self.load_model()
        
        # Real-time simulation data
        self.current_data = {
            'Temperature': [],
            'Humidity': [],
            'CO2': [],
            'WindSpeed': [],
            'PM2.5': [],
            'Time': []
        }
        
    def load_model(self):
        if os.path.exists(MODEL_PATH):
            self.model = joblib.load(MODEL_PATH)
            print("Model loaded successfully!")
        else:
            print("Model not found! Using sample predictions.")
    
    def simulate_real_time_data(self):
        """Simulate real-time environmental data"""
        base_temp = np.random.normal(28, 3)
        base_humidity = np.random.normal(65, 10)
        base_co2 = np.random.normal(420, 20)
        base_wind = np.random.normal(3.5, 0.5)
        
        # Add some realistic correlations
        temp = max(15, min(40, base_temp))
        humidity = max(30, min(90, base_humidity - (temp - 28) * 2))
        co2 = max(350, min(500, base_co2 + np.random.normal(0, 5)))
        wind = max(0.5, min(8, base_wind))
        
        # Predict PM2.5 or simulate if no model
        if self.model:
            features = np.array([[temp, humidity, co2, wind]])
            pm25 = max(0, self.model.predict(features)[0])
        else:
            pm25 = max(0, 30 + temp * 1.2 + co2 * 0.05 - wind * 3 + np.random.normal(0, 5))
        
        return temp, humidity, co2, wind, pm25
    
    def predict_future_trends(self, hours=24):
        """Predict future environmental trends"""
        future_data = []
        current_time = datetime.now()
        
        for i in range(hours):
            # Simulate gradual changes over time
            temp_trend = 28 + 5 * np.sin(i * np.pi / 12)  # Daily temperature cycle
            humidity_trend = 65 + 10 * np.cos(i * np.pi / 12)
            co2_trend = 420 + i * 0.5  # Gradual increase
            wind_trend = 3.5 + 2 * np.sin(i * np.pi / 8)
            
            if self.model:
                features = np.array([[temp_trend, humidity_trend, co2_trend, wind_trend]])
                pm25_pred = max(0, self.model.predict(features)[0])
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
    
    def create_dashboard(self):
        """Create real-time dashboard with predictions"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('EcoPredict: Real-Time Environmental Dashboard', fontsize=16, fontweight='bold')
        
        # Initialize empty lists for real-time data
        times = []
        temps = []
        humidity_vals = []
        co2_vals = []
        pm25_vals = []
        
        def update_dashboard(frame):
            # Clear previous plots
            ax1.clear()
            ax2.clear()
            ax3.clear()
            ax4.clear()
            
            # Get new real-time data
            temp, humidity, co2, wind, pm25 = self.simulate_real_time_data()
            current_time = datetime.now()
            
            # Store data (keep last 50 points)
            times.append(current_time)
            temps.append(temp)
            humidity_vals.append(humidity)
            co2_vals.append(co2)
            pm25_vals.append(pm25)
            
            if len(times) > 50:
                times.pop(0)
                temps.pop(0)
                humidity_vals.pop(0)
                co2_vals.pop(0)
                pm25_vals.pop(0)
            
            # Get future predictions
            future_df = self.predict_future_trends(12)
            
            # Plot 1: Temperature trend with prediction
            ax1.plot(times, temps, 'b-', linewidth=2, label='Current')
            ax1.plot(future_df['Time'], future_df['Temperature'], 'b--', alpha=0.7, label='Predicted')
            ax1.set_title('Temperature Trend & Forecast')
            ax1.set_ylabel('Temperature (°C)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: PM2.5 levels with prediction
            ax2.plot(times, pm25_vals, 'r-', linewidth=2, label='Current')
            ax2.plot(future_df['Time'], future_df['PM2.5'], 'r--', alpha=0.7, label='Predicted')
            ax2.set_title('PM2.5 Pollution Levels & Forecast')
            ax2.set_ylabel('PM2.5 (μg/m³)')
            ax2.axhline(y=50, color='orange', linestyle=':', label='Moderate')
            ax2.axhline(y=100, color='red', linestyle=':', label='Unhealthy')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Plot 3: Humidity and CO2
            ax3_twin = ax3.twinx()
            ax3.plot(times, humidity_vals, 'g-', linewidth=2, label='Humidity')
            ax3_twin.plot(times, co2_vals, 'brown', linewidth=2, label='CO2')
            ax3.set_title('Humidity & CO2 Levels')
            ax3.set_ylabel('Humidity (%)', color='g')
            ax3_twin.set_ylabel('CO2 (ppm)', color='brown')
            ax3.grid(True, alpha=0.3)
            
            # Plot 4: Current status indicators
            ax4.axis('off')
            ax4.set_title('Current Environmental Status')
            
            # Status indicators
            status_y = 0.8
            ax4.text(0.1, status_y, f'Temperature: {temp:.1f}C', fontsize=12, transform=ax4.transAxes)
            ax4.text(0.1, status_y-0.15, f'Humidity: {humidity:.1f}%', fontsize=12, transform=ax4.transAxes)
            ax4.text(0.1, status_y-0.3, f'CO2: {co2:.0f} ppm', fontsize=12, transform=ax4.transAxes)
            ax4.text(0.1, status_y-0.45, f'Wind: {wind:.1f} m/s', fontsize=12, transform=ax4.transAxes)
            
            # PM2.5 status with color coding
            pm25_color = 'green' if pm25 < 50 else 'orange' if pm25 < 100 else 'red'
            pm25_status = 'Good' if pm25 < 50 else 'Moderate' if pm25 < 100 else 'Unhealthy'
            ax4.text(0.1, status_y-0.6, f'PM2.5: {pm25:.1f} ug/m3 ({pm25_status})', 
                    fontsize=12, color=pm25_color, weight='bold', transform=ax4.transAxes)
            
            # Add timestamp
            ax4.text(0.1, 0.05, f'Last Update: {current_time.strftime("%H:%M:%S")}', 
                    fontsize=10, transform=ax4.transAxes)
            
            plt.tight_layout()
        
        # Create animation for real-time updates
        ani = animation.FuncAnimation(fig, update_dashboard, interval=2000, cache_frame_data=False)
        plt.show()
        
        return ani
    
    def show_prediction_summary(self):
        """Show 24-hour prediction summary"""
        future_df = self.predict_future_trends(24)
        
        print("\n24-Hour Environmental Forecast Summary:")
        print("=" * 50)
        print(f"Temperature: {future_df['Temperature'].min():.1f}C - {future_df['Temperature'].max():.1f}C")
        print(f"Humidity: {future_df['Humidity'].min():.1f}% - {future_df['Humidity'].max():.1f}%")
        print(f"CO2: {future_df['CO2'].min():.0f} - {future_df['CO2'].max():.0f} ppm")
        print(f"PM2.5: {future_df['PM2.5'].min():.1f} - {future_df['PM2.5'].max():.1f} ug/m3")
        
        # Air quality forecast
        avg_pm25 = future_df['PM2.5'].mean()
        if avg_pm25 < 50:
            print("\nAir Quality Forecast: GOOD")
        elif avg_pm25 < 100:
            print("\nAir Quality Forecast: MODERATE")
        else:
            print("\nAir Quality Forecast: UNHEALTHY")

def main():
    dashboard = EcoPredictDashboard()
    
    print("\nEcoPredict: Real-Time Environmental Dashboard")
    print("1. Start Real-Time Dashboard")
    print("2. Show 24-Hour Prediction Summary")
    print("3. Exit")
    
    while True:
        choice = input("\nEnter your choice (1/2/3): ")
        
        if choice == '1':
            print("Starting real-time dashboard... (Close window to return)")
            dashboard.create_dashboard()
        elif choice == '2':
            dashboard.show_prediction_summary()
        elif choice == '3':
            print("Exiting Dashboard.")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()
