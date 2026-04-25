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


# ─── Registry ──────────────────────────────────────────────────────────────────
GENERATORS: dict[str, BaseGenerator] = {
    g.id: g
    for g in [
        MockGenerator(),
        ElevenLabsGenerator(),
        SunoGenerator(),
        LyriaGenerator(),
    ]
}


def get_generator(generator_id: str) -> Optional[BaseGenerator]:
    return GENERATORS.get(generator_id)


def list_generators() -> list[str]:
    return list(GENERATORS.keys())
