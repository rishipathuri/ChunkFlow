from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.responses import FileResponse, JSONResponse
from starlette.staticfiles import StaticFiles


app = FastAPI(title="ChunkFlow Backend (Eye Tracking Demo)")

# Keep this demo simple. If you later split frontend/backend into different origins,
# tighten this allowlist.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class GazeIn(BaseModel):
    x: float = Field(..., description="Gaze x in pixels (viewport coordinates)")
    y: float = Field(..., description="Gaze y in pixels (viewport coordinates)")
    width: float = Field(..., description="Viewport width in pixels")
    height: float = Field(..., description="Viewport height in pixels")
    timestamp_ms: Optional[float] = Field(None, description="Client timestamp (ms)")
    confidence: Optional[float] = Field(None, description="Optional client confidence score")


class GazeOut(BaseModel):
    dx: float
    dy: float
    smoothDx: float
    smoothDy: float


_ema_dx: Optional[float] = None
_ema_dy: Optional[float] = None
_alpha: float = 0.35  # EMA smoothing factor (faster response)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/gaze", response_model=GazeOut)
def api_gaze(payload: GazeIn) -> GazeOut:
    """
    Very small “backend smoothing + normalization” step.

    The actual eye tracking runs in the browser (WebGazer). The backend converts the
    raw gaze (x,y) into normalized deltas and returns smoothed values that the
    frontend uses to pan the camera preview.
    """

    global _ema_dx, _ema_dy

    if payload.width <= 1 or payload.height <= 1:
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid width/height"},
        )

    # Normalize to [-1, 1], where 0 means "center of the screen".
    # dx: left=-1 .. right=+1
    dx = ((payload.x / payload.width) - 0.5) * 2.0
    dy = ((payload.y / payload.height) - 0.5) * 2.0
    dx = _clamp(dx, -1.5, 1.5)
    dy = _clamp(dy, -1.5, 1.5)

    if _ema_dx is None:
        _ema_dx = dx
        _ema_dy = dy
    else:
        _ema_dx = _alpha * dx + (1.0 - _alpha) * _ema_dx
        _ema_dy = _alpha * dy + (1.0 - _alpha) * _ema_dy

    # Return smoothed deltas. Frontend pans in the opposite direction.
    return GazeOut(dx=dx, dy=dy, smoothDx=_ema_dx, smoothDy=_ema_dy)

