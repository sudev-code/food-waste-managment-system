"""
CleanLoop FastAPI Backend
Serves simulated bin telemetry, India SWM Rules 2026 config, real ML/Soft Computing outputs,
and a Server-Sent Events (SSE) stream for live simulated sensor updates.
Run: uvicorn backend.app:app --reload --port 8000
"""
import asyncio
import json
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE_PATH = os.path.join(BASE_DIR, "data", "computed_bundle.json")

app = FastAPI(title="CleanLoop Smart Waste API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

def load_bundle():
    with open(BUNDLE_PATH) as f:
        return json.load(f)

@app.get("/api/health")
def health():
    return {"status": "ok", "simulated_telemetry": True}

@app.get("/api/bundle")
def get_bundle():
    return load_bundle()

@app.get("/api/provenance")
def get_provenance():
    return {"data_provenance": load_bundle()["provenance"], "swm_rules": load_bundle()["swm_rules"]}

@app.get("/api/stream/telemetry")
async def stream_telemetry():
    async def event_gen():
        data = load_bundle()
        idx = 0
        while True:
            b = data["bins"][idx % len(data["bins"])]
            payload = {"bin_id": b["id"], "ward": b["ward_name"], "fill_pct": b["fill_pct"], "gas_ppm": b["gas_ppm"], "is_simulated": True}
            yield f"data: {json.dumps(payload)}\n\n"
            idx += 1
            await asyncio.sleep(2.0)
    return StreamingResponse(event_gen(), media_type="text/event-stream")
