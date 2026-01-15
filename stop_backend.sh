#!/bin/bash
LOG_DIR="./logs"

echo "--- Stopping Okleo Backend Services ---"

if [ -f $LOG_DIR/orchestrator.pid ]; then
    PID1=$(cat $LOG_DIR/orchestrator.pid)
    echo "Stopping Orchestrator (PID $PID1)..."
    sudo kill $PID1
    rm $LOG_DIR/orchestrator.pid
fi

if [ -f $LOG_DIR/inference.pid ]; then
    PID2=$(cat $LOG_DIR/inference.pid)
    echo "Stopping Inference Engine (PID $PID2)..."
    sudo kill $PID2
    rm $LOG_DIR/inference.pid
fi

# Safety cleanup for any hanging uvicorn/python processes on our ports
sudo fuser -k 8000/tcp
sudo fuser -k 8001/tcp

echo "Done. All services stopped."
