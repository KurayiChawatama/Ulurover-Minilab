# Minilab Dashboard - Demo Mode

The dashboard is now ready to run with **fully simulated sensor data** for demo and screen recording purposes.

## Quick Start

### Option 1: Using the demo script
```bash
cd ~/Ulurover-Minilab/Simulated-Data-Demo
./start-demo.sh
```

### Option 2: Manual start
```bash
cd ~/Ulurover-Minilab/Simulated-Data-Demo/dashboard
source ~/miniconda3/etc/profile.d/conda.sh
conda activate base
SIMULATION_MODE=true python app.py
```

## What's Simulated

✅ **MQ-135 CO2 Sensors** - Generates realistic CO2 readings with:
  - Base level of ~400 ppm
  - Smooth oscillating trends
  - Gaussian noise and realistic variations
  - Two independent sensors (B1, B2)

✅ **Weather Station** - Generates realistic weather data with:
  - Temperature oscillations (20-30°C range)
  - Humidity variations (40-70% range)
  - Pressure changes (realistic atmospheric variation)
  - UV index, CO2, CH4, H2 sensor readings

✅ **All Graphs** - Real-time updating with:
  - Smooth plotting from Plotly
  - Live data updates every 500ms
  - Realistic looking charts for demo purposes

## Features Working

- ✅ Start/Stop live monitoring (MQ-135)
- ✅ Start/Stop weather monitoring
- ✅ Real-time graph updates
- ✅ All data points with realistic variations
- ✅ Timestamps and readings displayed

## Features Disabled

- ❌ Arduino/Serial connection (not needed)
- ❌ Camera streaming/recording
- ❌ File upload/media features
- ❌ Data export to CSV (can be added if needed)

## Dashboard Access

Once started, access at:
- **Local**: http://localhost:5000
- **Network**: http://<your-ip>:5000

## Demo Recording Tips

1. Start the dashboard with `./start-demo.sh`
2. Open browser to http://localhost:5000
3. Click "Start Live Monitor" button for MQ-135 sensors
4. Click "Start Weather Monitoring" button for weather data
5. Watch the graphs update with realistic simulated data
6. Start your screen recording tool
7. Interact with the dashboard - all data updates in real-time

The simulated data will cycle through realistic patterns, making it perfect for demo videos!

## Development Notes

The simulation mode is controlled by the `SIMULATION_MODE` environment variable in `app.py`:

```python
SIMULATION_MODE = os.getenv('SIMULATION_MODE', 'false').lower() == 'true'
```

When enabled:
- Serial connections are bypassed
- Simulated data generators provide realistic sensor readings
- All API endpoints return simulated data
- No hardware dependencies required
