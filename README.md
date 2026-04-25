# Hum to Music

Record a tune by humming or singing into your microphone, then generate AI music from it.

## Architecture

- **Backend**: FastAPI (Python) — receives audio, runs music generation, returns generated WAV
- **Frontend**: SolidJS + TypeScript + TailwindCSS — records audio via Web Audio API, visualizes waveform, uploads to backend
- **Music Generation**: Pluggable backends. Mock generator works offline; stubs included for ElevenLabs, Suno, and Google Lyria

## Quick Start

### 1. Backend

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run server
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

The backend will be available at `http://localhost:8000`.

### 2. Frontend

```bash
cd frontend

# Install dependencies
npm install

# Start dev server (proxies /api to localhost:8000)
npm run dev
```

The frontend will be available at `http://localhost:5173`.

## Generators

| Generator | ID | Needs API Key | Status |
|-----------|----|---------------|--------|
| Mock Harmonizer | `mock` | No | Works offline. Layers octaves + reverb for instant testing |
| **Fal.ai Stable Audio** | `fal-stable-audio` | Yes | High-quality stereo audio up to 47s |
| **Fal.ai MusicGen** | `fal-musicgen` | Yes | Meta's text-to-music model |
| **Fal.ai MAGNeT** | `fal-magnet` | Yes | Fast Meta MAGNeT text-to-music |
| **Fal.ai AudioGen** | `fal-audiogen` | Yes | Meta's text-to-sound-effects model |
| **Fal.ai Riffusion** | `fal-riffusion` | Yes | Spectrogram diffusion for music |
| ElevenLabs | `elevenlabs` | Yes | Stub — implement API call when you have access |
| Suno AI | `suno` | Yes | Stub — implement API call when you have access |
| Google Lyria | `lyria` | Yes | Stub — not yet publicly available |

### Fal.ai Setup

1. Get a free API key at [fal.ai/dashboard/keys](https://fal.ai/dashboard/keys)
2. Set it in your environment:
   ```bash
   export FAL_API_KEY="your_key_here"
   ```
3. Select any Fal.ai model from the frontend dropdown

The Fal.ai router submits jobs via Fal's queue API, polls for completion, and downloads the generated audio automatically. Duration is derived from your recording length (capped per model).

### Adding a Real Generator

1. Edit `backend/generators.py`
2. Subclass `BaseGenerator`
3. Implement `generate()` to call your music model API
4. Register it in the `GENERATORS` dict

Example:
```python
class MyModelGenerator(BaseGenerator):
    id = "mymodel"
    name = "My Model"
    description = "Description"
    requires_api_key = True

    def generate(self, input_path, audio_array, sample_rate, prompt, output_dir):
        # Call your API, save result to output_path, return path
        ...
```

## How It Works

1. User clicks **Start Recording** → browser requests mic access
2. Web Audio API captures input + draws real-time frequency visualizer on canvas
3. MediaRecorder saves audio as WebM blob
4. User clicks **Generate Music** → frontend `POST`s blob to `/upload`
5. Backend loads audio with `librosa`, runs selected generator
6. Mock generator: pitch-shifts octaves, adds reverb, time-stretches, loops to 5s
7. Backend returns generated WAV → frontend plays it back

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Server status + available generators |
| `/generators` | GET | List generator metadata |
| `/upload` | POST | Upload audio file, generate music |

### Upload parameters
- `file`: Audio blob (wav, mp3, webm, ogg, m4a)
- `generator`: Generator ID (default: `mock`)
- `prompt`: Optional text prompt for the generator

## Project Structure

```
hum-to-music/
├── backend/
│   ├── app.py              # FastAPI app
│   ├── generators.py       # Pluggable music generators
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.tsx         # Main SolidJS app
│   │   ├── index.tsx       # Entry point
│   │   └── index.css       # Tailwind imports
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   ├── tailwind.config.js
│   └── tsconfig.json
└── README.md
```

## Requirements

- Python 3.10+
- Node.js 18+
- Modern browser with Web Audio API support

## License

MIT
