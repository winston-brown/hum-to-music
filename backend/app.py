"""
Hum-to-Music FastAPI Backend
Receives audio recordings, runs music generation, returns generated audio.
"""
import os
import io
import tempfile
import shutil
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import soundfile as sf
import librosa

from generators import get_generator, list_generators

# ─── Config ──────────────────────────────────────────────────────────────────
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./uploads")
GENERATED_DIR = os.getenv("GENERATED_DIR", "./generated")
DEFAULT_GENERATOR = os.getenv("DEFAULT_GENERATOR", "mock")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(GENERATED_DIR, exist_ok=True)

# ─── FastAPI App ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Hum-to-Music API",
    description="Record a tune, generate music from it.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Models ──────────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    generators: list[str]
    default_generator: str


class GenerationResponse(BaseModel):
    success: bool
    generator_used: str
    input_duration_seconds: float
    output_file: str
    message: str


# ─── Helpers ─────────────────────────────────────────────────────────────────
def save_upload(file: UploadFile) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ext = os.path.splitext(file.filename or ".wav")[1] or ".wav"
    path = os.path.join(UPLOAD_DIR, f"upload_{ts}{ext}")
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return path


def load_audio(path: str, target_sr: int = 22050) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=target_sr, mono=True)
    return y, sr


# ─── Endpoints ───────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        generators=list_generators(),
        default_generator=DEFAULT_GENERATOR,
    )


@app.post("/upload")
async def upload_audio(
    file: UploadFile = File(...),
    generator: str = Query(default=DEFAULT_GENERATOR, description="Generator to use"),
    prompt: Optional[str] = Query(default=None, description="Optional text prompt for the generator"),
):
    """
    Upload a recorded audio file (wav, mp3, webm, ogg, m4a).
    The backend will run music generation and return the generated audio.
    """
    allowed_exts = {".wav", ".mp3", ".webm", ".ogg", ".m4a", ".flac", ".aac"}
    ext = os.path.splitext(file.filename or "")[1].lower()
    is_valid_type = file.content_type and any(
        file.content_type.startswith(t) for t in ["audio/", "video/webm"]
    )
    is_valid_ext = ext in allowed_exts
    if not (is_valid_type or is_valid_ext):
        raise HTTPException(400, detail=f"File must be an audio file (got content_type={file.content_type}, ext={ext})")

    # Save uploaded file
    upload_path = save_upload(file)

    try:
        # Load audio
        y, sr = load_audio(upload_path)
        duration = float(len(y) / sr)

        if duration < 0.5:
            raise HTTPException(400, detail="Audio too short (min 0.5s)")
        if duration > 60:
            raise HTTPException(400, detail="Audio too long (max 60s)")

        # Run generation
        gen = get_generator(generator)
        if gen is None:
            raise HTTPException(400, detail=f"Unknown generator: {generator}")

        output_path = gen.generate(
            input_path=upload_path,
            audio_array=y,
            sample_rate=sr,
            prompt=prompt or "",
            output_dir=GENERATED_DIR,
        )

        # Return the generated audio file
        return FileResponse(
            output_path,
            media_type="audio/wav",
            filename=os.path.basename(output_path),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, detail=f"Generation failed: {str(e)}")


@app.get("/generators")
def generators():
    """List available music generators."""
    return {
        "generators": [
            {
                "id": g.id,
                "name": g.name,
                "description": g.description,
                "requires_api_key": g.requires_api_key,
            }
            for g in list_generators()
        ]
    }


@app.get("/")
def root():
    return {"message": "Hum-to-Music API. POST /upload with an audio file."}


# ─── Entrypoint ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
