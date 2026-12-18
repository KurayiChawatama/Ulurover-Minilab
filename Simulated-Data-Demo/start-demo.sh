#!/bin/bash
# Minilab Dashboard Demo Mode - Simulated Data
# This script starts the dashboard with simulated sensor data for demo/recording purposes

echo "======================================"
echo "  Minilab Dashboard - DEMO MODE"
echo "======================================"
echo ""
echo "🔬 Running with SIMULATED DATA"
echo "   - MQ-135 CO2 sensors: Simulated"
echo "   - Weather station: Simulated"
echo "   - Graphs will update with realistic data"
echo ""

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate base

# Navigate to this demo's dashboard directory, independent of the caller's cwd.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/dashboard"

# Get local IP address
IP=$(hostname -I | awk '{print $1}')

echo "✅ Dashboard starting..."
echo ""
echo "📡 Access the dashboard at:"
echo "   - Local:   http://localhost:5000"
if [ ! -z "$IP" ]; then
    echo "   - Network: http://$IP:5000"
fi
echo ""
echo "📊 All graphs will show SIMULATED sensor data"
echo "🎯 Ready for demo recording!"
echo ""
echo "Press Ctrl+C to stop the server"
echo "======================================"
echo ""

# Start Flask app with simulation mode enabled
SIMULATION_MODE=true python app.py
