#!/bin/bash

VENV_PATH="./venv/bin/activate" 
LOG_DIR="./logs"
mkdir -p $LOG_DIR

# Setup PYTHONPATH for the DDSP-SVC environment
ABS_PWD=$(pwd)
# We add DDSP-SVC to the path so that 'import gui' or internal modules work
export PYTHONPATH=$ABS_PWD:$ABS_PWD/DDSP-SVC:$PYTHONPATH

echo "--- Starting Okleo Backend Services (SUDO) ---"

# Use 'sudo -E' to keep the PYTHONPATH we just set
echo "[1/2] Starting Orchestrator on Port 8000..."
sudo -E $ABS_PWD/venv/bin/python main.py > $LOG_DIR/orchestrator.log 2>&1 &
echo $! > $LOG_DIR/orchestrator.pid

echo "[2/2] Starting Voice Engine on Port 8001..."
sudo -E $ABS_PWD/venv/bin/python inference.py > $LOG_DIR/inference.log 2>&1 &
echo $! > $LOG_DIR/inference.pid

echo "---------------------------------------"
echo "Services are running as ROOT to access SSL certs."
echo "Logs available in $LOG_DIR"
