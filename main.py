# =========================
# main.py  (DROP-IN READY)
# =========================
import os
import requests
import asyncio
import tempfile
import math

from fastapi import (
    FastAPI,
    BackgroundTasks,
    WebSocket,
    WebSocketDisconnect,
    UploadFile,
    File,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from orchestrator import VoiceOrchestrator
from inference import RVCRealtimeEngine
from pitch_manager import PitchManager

# --------------------------------------------------
# APP
# --------------------------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

status_db = {}

# --------------------------------------------------
# MODELS
# --------------------------------------------------
class TrainReq(BaseModel):
    model_name: str
    voice_url: str


# --------------------------------------------------
# TRAINING
# --------------------------------------------------
def train_rvc(model: str, url: str):
    try:
        status_db[model] = {"state": "processing", "message": "Downloading voice"}

        os.makedirs("/tmp", exist_ok=True)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir="/tmp") as tmp:
            local_wav = tmp.name
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        tmp.write(chunk)

        status_db[model]["message"] = "Training RVC model"

        orch = VoiceOrchestrator(model)
        orch.execute(local_wav)

        status_db[model] = {"state": "ready", "message": "Model ready"}

    except Exception as e:
        status_db[model] = {"state": "failed", "message": str(e)}


# --------------------------------------------------
# API
# --------------------------------------------------
@app.post("/api/pretrain")
async def rvc_train(req: TrainReq, bg: BackgroundTasks):
    if req.model_name in status_db and status_db[req.model_name]["state"] == "processing":
        return {"status": "already_processing"}
    bg.add_task(train_rvc, req.model_name, req.voice_url)
    return {"status": "accepted"}


@app.get("/api/pretrain-status/{model}")
async def rvc_status(model: str):
    if model in status_db:
        return status_db[model]

    model_path = f"rvc_core/assets/weights/{model}.pth"
    if os.path.exists(model_path):
        return {"state": "ready", "message": "Model ready"}

    return {"state": "idle", "message": "Not found"}


# --------------------------------------------------
# PITCH CALIBRATION
# --------------------------------------------------
@app.post("/api/pitch-calibrate/{model}")
async def pitch_calibrate(model: str, file: UploadFile = File(...)):
    try:
        os.makedirs("/tmp", exist_ok=True)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        pitch_manager = PitchManager()

        user_pitch = pitch_manager.get_median_pitch(tmp_path)
        target_pitch = pitch_manager.scan_model_dataset(model)

        if user_pitch == 0 or target_pitch == 0:
            return {"status": "failed", "reason": "Pitch detection failed"}

        transpose = round(12 * math.log2(target_pitch / user_pitch))

        return {
            "status": "ok",
            "user_pitch_hz": round(user_pitch, 2),
            "target_pitch_hz": round(target_pitch, 2),
            "transpose": transpose,
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}


# --------------------------------------------------
# REALTIME WEBSOCKET
# --------------------------------------------------
@app.websocket("/ws/{model}")
async def ws_rvc(ws: WebSocket, model: str):
    await ws.accept()

    # transpose passed as query param ?transpose=3
    params = ws.query_params
    transpose = int(params.get("transpose", 0))

    engine = RVCRealtimeEngine(model, transpose=transpose)

    try:
        while True:
            data = await ws.receive_bytes()
            out = await asyncio.to_thread(engine.process, data)
            if out:
                await ws.send_bytes(out)

    except WebSocketDisconnect:
        print("Client disconnected")


# --------------------------------------------------
# MAIN
# --------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        ssl_keyfile="/etc/letsencrypt/live/okleo.mooo.com/privkey.pem",
        ssl_certfile="/etc/letsencrypt/live/okleo.mooo.com/fullchain.pem",
    )
