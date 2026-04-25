"""
Pluggable music generation backends.

To add a new generator:
1. Subclass BaseGenerator
2. Implement generate()
3. Register it in GENERATORS dict at bottom
"""
import os
import abc
import tempfile
from datetime import datetime
from typing import Optional

import numpy as np
import soundfile as sf
import librosa


class BaseGenerator(abc.ABC):
    """Abstract base for music generators."""

    id: str = ""
    name: str = ""
    description: str = ""
    requires_api_key: bool = False

    @abc.abstractmethod
    def generate(
        self,
        input_path: str,
        audio_array: np.ndarray,
        sample_rate: int,
        prompt: str,
        output_dir: str,
    ) -> str:
        """
        Generate music from the input audio.
        Returns the path to the generated audio file.
        """
        pass

    def _output_path(self, output_dir: str, suffix: str = ".wav") -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return os.path.join(output_dir, f"generated_{self.id}_{ts}{suffix}")


# ─── Mock Generator (works offline, no API key) ────────────────────────────
class MockGenerator(BaseGenerator):
    """
    Mock generator for testing the pipeline.
    Applies fun audio effects: harmonization + reverb + octave layering
    so you hear a transformed version of your hum immediately.
    """

    id = "mock"
    name = "Mock Harmonizer"
    description = "Offline mock that layers octaves and adds reverb. No API key needed."
    requires_api_key = False

    def generate(
        self,
        input_path: str,
        audio_array: np.ndarray,
        sample_rate: int,
        prompt: str,
        output_dir: str,
    ) -> str:
        y = audio_array.astype(np.float32)
        sr = sample_rate

        # Normalize
        y = y / (np.max(np.abs(y)) + 1e-8)

        # Layer octaves for richness
        y_octave_up = librosa.effects.pitch_shift(y, sr=sr, n_steps=12)
        y_octave_down = librosa.effects.pitch_shift(y, sr=sr, n_steps=-12)
        y_fifth = librosa.effects.pitch_shift(y, sr=sr, n_steps=7)

        # Mix layers
        mixed = (
            y * 0.5
            + y_octave_up * 0.2
            + y_octave_down * 0.15
            + y_fifth * 0.15
        )
        mixed = mixed / (np.max(np.abs(mixed)) + 1e-8)

        # Simple reverb via convolution with exponential decay
        def simple_reverb(signal, sr, decay=0.5, reflections=5):
            ir = np.zeros(int(sr * 1.5))
            pos = 0
            for i in range(reflections):
                pos += int(sr * (0.05 + 0.03 * i))
                if pos < len(ir):
                    ir[pos] = decay ** (i + 1)
            ir += np.random.normal(0, 0.001, len(ir))
            reverbed = np.convolve(signal, ir, mode="full")[: len(signal)]
            return reverbed

        mixed = mixed * 0.7 + simple_reverb(mixed, sr) * 0.3
        mixed = mixed / (np.max(np.abs(mixed)) + 1e-8)

        # Slight tempo stretch for musical feel
        mixed = librosa.effects.time_stretch(mixed, rate=0.95)

        # Fade in/out
        fade_len = min(int(sr * 0.1), len(mixed) // 4)
        mixed[:fade_len] *= np.linspace(0, 1, fade_len)
        mixed[-fade_len:] *= np.linspace(1, 0, fade_len)

        # Pad to at least 5 seconds
        target_len = max(len(mixed), sr * 5)
        if len(mixed) < target_len:
            # Loop with crossfade
            loops = []
            while sum(len(l) for l in loops) < target_len:
                loops.append(mixed)
            mixed = np.concatenate(loops)[:target_len]

        out_path = self._output_path(output_dir)
        sf.write(out_path, mixed, sr)
        return out_path


# ─── ElevenLabs Music Generator (stub — requires API key) ──────────────────
class ElevenLabsGenerator(BaseGenerator):
    """
    ElevenLabs music/voice generation.
    Requires ELEVENLABS_API_KEY env var.
    """

    id = "elevenlabs"
    name = "ElevenLabs"
    description = "ElevenLabs audio generation. Set ELEVENLABS_API_KEY."
    requires_api_key = True

    def generate(
        self,
        input_path: str,
        audio_array: np.ndarray,
        sample_rate: int,
        prompt: str,
        output_dir: str,
    ) -> str:
        api_key = os.getenv("ELEVENLABS_API_KEY")
        if not api_key:
            raise RuntimeError("ELEVENLABS_API_KEY not set")

        # ElevenLabs doesn't have a direct 'audio-to-music' API yet,
        # but you can use their voice cloning + text-to-sound APIs.
        # This is a stub — implement the actual API call when ready.
        raise NotImplementedError(
            "ElevenLabs music generation not yet implemented. "
            "Use the mock generator for testing, or implement the API call here."
        )


# ─── Suno AI Generator (stub — requires API key) ────────────────────────────
class SunoGenerator(BaseGenerator):
    """
    Suno AI music generation.
    Requires SUNO_API_KEY env var.
    Suno's official API is limited; this is a stub for when you have access.
    """

    id = "suno"
    name = "Suno AI"
    description = "Suno AI music generation. Set SUNO_API_KEY."
    requires_api_key = True

    def generate(
        self,
        input_path: str,
        audio_array: np.ndarray,
        sample_rate: int,
        prompt: str,
        output_dir: str,
    ) -> str:
        api_key = os.getenv("SUNO_API_KEY")
        if not api_key:
            raise RuntimeError("SUNO_API_KEY not set")

        raise NotImplementedError(
            "Suno API music generation not yet implemented. "
            "Use the mock generator for testing, or implement the API call here."
        )


# ─── Google Lyria Generator (stub — not publicly available) ──────────────
class LyriaGenerator(BaseGenerator):
    """
    Google DeepMind Lyria music generation model.
    Not yet publicly available via API. This is a placeholder.
    When it becomes available, implement the API call here.
    """

    id = "lyria"
    name = "Google Lyria"
    description = "Google DeepMind Lyria. Not yet publicly available."
    requires_api_key = True

    def generate(
        self,
        input_path: str,
        audio_array: np.ndarray,
        sample_rate: int,
        prompt: str,
        output_dir: str,
    ) -> str:
        raise NotImplementedError(
            "Google Lyria is not yet publicly available via API. "
            "Use the mock generator for testing."
        )


# ─── Fal.ai Model Router ─────────────────────────────────────────────────────
class FalGenerator(BaseGenerator):
    """
    Fal.ai model router for music & audio generation.
    Requires FAL_API_KEY env var.
    Supports multiple models: stable-audio, musicgen, magnet, audiogen, riffusion.
    """

    requires_api_key = True

    # Available Fal.ai audio/music models
    FAL_MODELS = {
        "fal-stable-audio": {
            "endpoint": "fal-ai/stable-audio",
            "name": "Stable Audio Open",
            "description": "High-quality stereo audio generation up to 47s via Fal.ai",
            "default_duration": 10,
        },
        "fal-musicgen": {
            "endpoint": "fal-ai/musicgen",
            "name": "MusicGen (Meta)",
            "description": "Meta's text-to-music generation model via Fal.ai",
            "default_duration": 10,
        },
        "fal-magnet": {
            "endpoint": "fal-ai/magnet",
            "name": "MAGNeT (Meta)",
            "description": "Fast Meta MAGNeT text-to-music via Fal.ai",
            "default_duration": 10,
        },
        "fal-audiogen": {
            "endpoint": "fal-ai/audiogen",
            "name": "AudioGen (Meta)",
            "description": "Meta's text-to-sound-effects model via Fal.ai",
            "default_duration": 10,
        },
        "fal-riffusion": {
            "endpoint": "fal-ai/riffusion",
            "name": "Riffusion",
            "description": "Spectrogram diffusion for music generation via Fal.ai",
            "default_duration": 10,
        },
    }

    def __init__(self, model_key: str):
        config = self.FAL_MODELS[model_key]
        self._id = model_key
        self._name = config["name"]
        self._description = config["description"]
        self.endpoint = config["endpoint"]
        self.default_duration = config["default_duration"]

    @property
    def id(self) -> str:
        return self._id

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    def _build_payload(self, prompt: str, duration: int) -> dict:
        """Build model-specific payload."""
        if self.endpoint == "fal-ai/stable-audio":
            return {
                "prompt": prompt or "melodic instrumental music",
                "negative_prompt": "low quality, noisy, distorted",
                "seconds_total": min(duration, 47),
                "steps": 100,
                "cfg_scale": 7,
            }
        elif self.endpoint in ("fal-ai/musicgen", "fal-ai/magnet"):
            return {
                "prompt": prompt or "melodic instrumental music",
                "duration": min(duration, 30),
                "top_k": 250,
                "top_p": 0.0,
                "temperature": 1.0,
                "guidance_scale": 3.0,
            }
        elif self.endpoint == "fal-ai/audiogen":
            return {
                "prompt": prompt or "musical sound",
                "duration": min(duration, 10),
                "top_k": 250,
                "top_p": 0.0,
                "temperature": 1.0,
                "guidance_scale": 3.0,
            }
        elif self.endpoint == "fal-ai/riffusion":
            return {
                "prompt": prompt or "melodic instrumental music",
                "num_inference_steps": 50,
            }
        else:
            return {"prompt": prompt or "music"}

    def _extract_audio_url(self, result: dict) -> str:
        """Extract audio URL from model-specific result."""
        # Try common result shapes across Fal.ai models
        if "audio_file" in result:
            return result["audio_file"]["url"] if isinstance(result["audio_file"], dict) else result["audio_file"]
        if "audio" in result:
            return result["audio"]["url"] if isinstance(result["audio"], dict) else result["audio"]
        if "audio_url" in result:
            return result["audio_url"]
        if "output" in result and isinstance(result["output"], dict):
            return self._extract_audio_url(result["output"])
        # Fallback: look for any key ending in _url or containing audio
        for key, value in result.items():
            if isinstance(value, str) and (value.endswith(".wav") or value.endswith(".mp3") or value.endswith(".flac")):
                return value
            if isinstance(value, dict) and "url" in value:
                url = value["url"]
                if isinstance(url, str) and (".wav" in url or ".mp3" in url or ".flac" in url):
                    return url
        raise RuntimeError(f"Could not find audio URL in Fal.ai response: {result}")

    def generate(
        self,
        input_path: str,
        audio_array: np.ndarray,
        sample_rate: int,
        prompt: str,
        output_dir: str,
    ) -> str:
        import httpx
        import time

        api_key = os.getenv("FAL_API_KEY")
        if not api_key:
            raise RuntimeError("FAL_API_KEY not set. Get one at https://fal.ai/dashboard/keys")

        # Derive duration from input audio (capped per model)
        duration = int(len(audio_array) / sample_rate)
        if duration < 3:
            duration = self.default_duration

        payload = self._build_payload(prompt, duration)
        queue_url = f"https://queue.fal.run/{self.endpoint}"
        headers = {
            "Authorization": f"Key {api_key}",
            "Content-Type": "application/json",
        }

        # 1. Submit to queue
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(queue_url, json=payload, headers=headers)
            if resp.status_code != 200:
                raise RuntimeError(f"Fal.ai queue submission failed: {resp.status_code} {resp.text}")
            queue_data = resp.json()
            request_id = queue_data.get("request_id")
            if not request_id:
                raise RuntimeError(f"No request_id in Fal.ai response: {queue_data}")

            # 2. Poll for completion
            status_url = f"{queue_url}/requests/{request_id}/status"
            result_url = f"{queue_url}/requests/{request_id}"
            max_wait = 300  # 5 minutes max
            poll_interval = 2
            elapsed = 0

            while elapsed < max_wait:
                status_resp = client.get(status_url, headers=headers)
                if status_resp.status_code == 200:
                    status_data = status_resp.json()
                    status = status_data.get("status", "").upper()
                    if status == "COMPLETED":
                        break
                    elif status == "FAILED":
                        raise RuntimeError(f"Fal.ai generation failed: {status_data}")
                time.sleep(poll_interval)
                elapsed += poll_interval
            else:
                raise RuntimeError("Fal.ai generation timed out after 5 minutes")

            # 3. Fetch result
            result_resp = client.get(result_url, headers=headers)
            if result_resp.status_code != 200:
                raise RuntimeError(f"Fal.ai result fetch failed: {result_resp.status_code} {result_resp.text}")
            result = result_resp.json()

            # 4. Download audio
            audio_url = self._extract_audio_url(result)
            audio_resp = client.get(audio_url, timeout=60.0)
            if audio_resp.status_code != 200:
                raise RuntimeError(f"Failed to download generated audio: {audio_resp.status_code}")

            out_path = self._output_path(output_dir, suffix=".wav")
            with open(out_path, "wb") as f:
                f.write(audio_resp.content)
            return out_path


# ─── Registry ──────────────────────────────────────────────────────────────────
GENERATORS: dict[str, BaseGenerator] = {
    g.id: g
    for g in [
        MockGenerator(),
        ElevenLabsGenerator(),
        SunoGenerator(),
        LyriaGenerator(),
        *[
            FalGenerator(model_key)
            for model_key in FalGenerator.FAL_MODELS.keys()
        ],
    ]
}


def get_generator(generator_id: str) -> Optional[BaseGenerator]:
    return GENERATORS.get(generator_id)


def list_generators() -> list[str]:
    return list(GENERATORS.keys())
