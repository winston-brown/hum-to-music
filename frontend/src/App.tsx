import { createSignal, createEffect, onCleanup, onMount, Show } from 'solid-js';

type RecordingState = 'idle' | 'requesting' | 'recording' | 'stopped';

type GeneratorInfo = {
  id: string;
  name: string;
  description: string;
  requires_api_key: boolean;
};

const API_BASE = import.meta.env.DEV ? '/api' : '';

export default function App() {
  // ─── State ──────────────────────────────────────────────────────────────────
  const [state, setState] = createSignal<RecordingState>('idle');
  const [recordingTime, setRecordingTime] = createSignal(0);
  const [audioBlob, setAudioBlob] = createSignal<Blob | null>(null);
  const [audioUrl, setAudioUrl] = createSignal<string | null>(null);
  const [generatedUrl, setGeneratedUrl] = createSignal<string | null>(null);
  const [generators, setGenerators] = createSignal<GeneratorInfo[]>([]);
  const [selectedGenerator, setSelectedGenerator] = createSignal('mock');
  const [prompt, setPrompt] = createSignal('');
  const [loading, setLoading] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);
  const [progress, setProgress] = createSignal('');

  // ─── Refs ──────────────────────────────────────────────────────────────────
  let mediaRecorder: MediaRecorder | null = null;
  let audioChunks: Blob[] = [];
  let audioContext: AudioContext | null = null;
  let analyser: AnalyserNode | null = null;
  let source: MediaStreamAudioSourceNode | null = null;
  let animationId: number = 0;
  let timerInterval: number = 0;
  let canvasRef: HTMLCanvasElement | undefined;

  // ─── Load generators on mount ────────────────────────────────────────
  onMount(async () => {
    try {
      const res = await fetch(`${API_BASE}/generators`);
      const data = await res.json();
      setGenerators(data.generators || []);
    } catch (e) {
      console.error('Failed to load generators:', e);
      setGenerators([
        { id: 'mock', name: 'Mock Harmonizer', description: 'Offline effects', requires_api_key: false },
      ]);
    }
  });

  onCleanup(() => {
    if (animationId) cancelAnimationFrame(animationId);
    if (timerInterval) clearInterval(timerInterval);
    if (audioContext) audioContext.close();
    if (audioUrl()) URL.revokeObjectURL(audioUrl()!);
    if (generatedUrl()) URL.revokeObjectURL(generatedUrl()!);
  });

  // ─── Visualizer ─────────────────────────────────────────────────────────────────
  const drawVisualizer = () => {
    if (!canvasRef || !analyser) return;
    const canvas = canvasRef;
    const ctx = canvas.getContext('2d')!;
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    const draw = () => {
      animationId = requestAnimationFrame(draw);
      analyser!.getByteFrequencyData(dataArray);

      ctx.fillStyle = 'rgb(17, 24, 39)';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      const barWidth = (canvas.width / bufferLength) * 2.5;
      let barHeight;
      let x = 0;

      for (let i = 0; i < bufferLength; i++) {
        barHeight = dataArray[i] / 2;

        const r = barHeight + 25 * (i / bufferLength);
        const g = 250 * (i / bufferLength);
        const b = 50;

        ctx.fillStyle = `rgb(${Math.floor(r)}, ${Math.floor(g)}, ${b})`;
        ctx.fillRect(x, canvas.height - barHeight, barWidth, barHeight);

        x += barWidth + 1;
      }
    };

    draw();
  };

  // ─── Recording Control ───────────────────────────────────────────────────
  const startRecording = async () => {
    setError(null);
    setGeneratedUrl(null);
    setAudioBlob(null);
    if (audioUrl()) {
      URL.revokeObjectURL(audioUrl()!);
      setAudioUrl(null);
    }

    try {
      setState('requesting');
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

      audioContext = new AudioContext();
      analyser = audioContext.createAnalyser();
      analyser.fftSize = 256;
      source = audioContext.createMediaStreamSource(stream);
      source.connect(analyser);

      mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
      audioChunks = [];

      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) audioChunks.push(e.data);
      };

      mediaRecorder.onstop = () => {
        const blob = new Blob(audioChunks, { type: 'audio/webm' });
        setAudioBlob(blob);
        setAudioUrl(URL.createObjectURL(blob));
        setState('stopped');
        stream.getTracks().forEach((t) => t.stop());
      };

      mediaRecorder.start();
      setState('recording');
      setRecordingTime(0);

      timerInterval = window.setInterval(() => {
        setRecordingTime((t) => t + 1);
      }, 1000);

      drawVisualizer();
    } catch (err: any) {
      setError(err.message || 'Failed to access microphone');
      setState('idle');
    }
  };

  const stopRecording = () => {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
      mediaRecorder.stop();
    }
    if (timerInterval) clearInterval(timerInterval);
    if (animationId) cancelAnimationFrame(animationId);
    if (audioContext) audioContext.close();
  };

  // ─── Upload & Generate ───────────────────────────────────────────────────
  const generateMusic = async () => {
    const blob = audioBlob();
    if (!blob) return;

    setLoading(true);
    setError(null);
    setProgress('Uploading your tune...');

    try {
      const formData = new FormData();
      formData.append('file', blob, 'recording.webm');

      const params = new URLSearchParams();
      params.append('generator', selectedGenerator());
      if (prompt()) params.append('prompt', prompt());

      setProgress('Generating music... (this may take a moment)');

      const res = await fetch(`${API_BASE}/upload?${params.toString()}`, {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const text = await res.text();
        throw new Error(text || `HTTP ${res.status}`);
      }

      const generatedBlob = await res.blob();
      if (generatedUrl()) URL.revokeObjectURL(generatedUrl()!);
      setGeneratedUrl(URL.createObjectURL(generatedBlob));
      setProgress('');
    } catch (err: any) {
      setError(err.message || 'Generation failed');
      setProgress('');
    } finally {
      setLoading(false);
    }
  };

  const formatTime = (s: number) => {
    const m = Math.floor(s / 60);
    const sec = s % 60;
    return `${m}:${sec.toString().padStart(2, '0')}`;
  };

  // ─── Render ────────────────────────────────────────────────────────────────────
  return (
    <div class="min-h-screen flex flex-col items-center justify-start pt-12 px-4">
      <div class="w-full max-w-2xl">
        {/* Header */}
        <div class="text-center mb-10">
          <h1 class="text-5xl font-bold bg-gradient-to-r from-pink-500 via-purple-500 to-cyan-500 bg-clip-text text-transparent mb-3">
            Hum to Music
          </h1>
          <p class="text-gray-400 text-lg">
            Hum or sing a tune → AI generates music from it
          </p>
        </div>

        {/* Error */}
        <Show when={error()}>
          <div class="mb-6 p-4 bg-red-900/30 border border-red-500/50 rounded-xl text-red-200">
            {error()}
          </div>
        </Show>

        {/* Generator Selector */}
        <div class="mb-8 p-5 bg-gray-800/50 rounded-xl border border-gray-700">
          <label class="block text-sm font-medium text-gray-300 mb-2">
            Music Generator
          </label>
          <select
            value={selectedGenerator()}
            onChange={(e) => setSelectedGenerator(e.currentTarget.value)}
            class="w-full bg-gray-900 border border-gray-600 rounded-lg px-4 py-2 text-white focus:outline-none focus:ring-2 focus:ring-purple-500"
          >
            {generators().map((g) => (
              <option value={g.id}>
                {g.name} {g.requires_api_key ? '(⚡ API key required)' : '(free — no key)'}
              </option>
            ))}
          </select>
          <Show when={generators().find((g) => g.id === selectedGenerator())}>
            <p class="mt-2 text-xs text-gray-400">
              {generators().find((g) => g.id === selectedGenerator())?.description}
            </p>
          </Show>

          <label class="block text-sm font-medium text-gray-300 mt-4 mb-2">
            Optional Prompt
          </label>
          <input
            type="text"
            value={prompt()}
            onInput={(e) => setPrompt(e.currentTarget.value)}
            placeholder="e.g. dreamy ambient, upbeat pop, cinematic orchestral..."
            class="w-full bg-gray-900 border border-gray-600 rounded-lg px-4 py-2 text-white placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-purple-500"
          />
        </div>

        {/* Visualizer + Record Button */}
        <div class="mb-8">
          <canvas
            ref={canvasRef}
            width={700}
            height={160}
            class="w-full h-40 rounded-xl bg-gray-900 border border-gray-700 mb-4"
          />

          <div class="flex items-center justify-center gap-4">
            <Show
              when={state() === 'recording'}
              fallback={
                <button
                  onClick={startRecording}
                  disabled={state() === 'requesting'}
                  class="flex items-center gap-2 px-8 py-4 bg-gradient-to-r from-pink-600 to-purple-600 hover:from-pink-500 hover:to-purple-500 disabled:opacity-50 rounded-full font-semibold text-lg transition-all shadow-lg hover:shadow-purple-500/25"
                >
                  <span class="w-4 h-4 rounded-full bg-white animate-pulse" />
                  {state() === 'requesting' ? 'Accessing mic...' : 'Start Recording'}
                </button>
              }
            >
              <button
                onClick={stopRecording}
                class="flex items-center gap-2 px-8 py-4 bg-red-600 hover:bg-red-500 rounded-full font-semibold text-lg transition-all shadow-lg hover:shadow-red-500/25"
              >
                <span class="w-4 h-4 rounded-sm bg-white" />
                Stop ({formatTime(recordingTime())})
              </button>
            </Show>
          </div>
        </div>

        {/* Playback of original */}
        <Show when={audioUrl()}>
          <div class="mb-6 p-5 bg-gray-800/50 rounded-xl border border-gray-700">
            <h3 class="text-sm font-semibold text-gray-300 mb-3 uppercase tracking-wider">
              Your Recording
            </h3>
            <audio src={audioUrl()!} controls class="w-full" />
          </div>
        </Show>

        {/* Generate Button */}
        <Show when={audioBlob() && !generatedUrl()}>
          <div class="mb-8 text-center">
            <button
              onClick={generateMusic}
              disabled={loading()}
              class="px-10 py-4 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 disabled:opacity-50 rounded-full font-bold text-xl transition-all shadow-lg hover:shadow-cyan-500/25"
            >
              {loading() ? 'Generating...' : '✨ Generate Music'}
            </button>
          </div>
        </Show>

        {/* Progress */}
        <Show when={progress()}>
          <div class="mb-6 text-center text-cyan-300 animate-pulse">
            {progress()}
          </div>
        </Show>

        {/* Generated Result */}
        <Show when={generatedUrl()}>
          <div class="mb-8 p-6 bg-gradient-to-br from-purple-900/30 to-cyan-900/30 rounded-xl border border-purple-500/30">
            <h3 class="text-lg font-bold text-white mb-4 flex items-center gap-2">
              <span>✨</span> Generated Music
            </h3>
            <audio src={generatedUrl()!} controls class="w-full mb-4" />
            <a
              href={generatedUrl()!}
              download="generated-music.wav"
              class="inline-block px-4 py-2 bg-gray-800 hover:bg-gray-700 rounded-lg text-sm font-medium transition-colors"
            >
              Download WAV
            </a>
          </div>
        </Show>

        {/* Reset */}
        <Show when={generatedUrl() || audioBlob()}>
          <div class="text-center mb-12">
            <button
              onClick={() => {
                setAudioBlob(null);
                if (audioUrl()) URL.revokeObjectURL(audioUrl()!);
                setAudioUrl(null);
                if (generatedUrl()) URL.revokeObjectURL(generatedUrl()!);
                setGeneratedUrl(null);
                setState('idle');
                setRecordingTime(0);
                setError(null);
                setProgress('');
              }}
              class="text-gray-400 hover:text-white text-sm underline transition-colors"
            >
              Record another tune
            </button>
          </div>
        </Show>

        {/* Footer */}
        <div class="text-center text-xs text-gray-600 pb-8">
          <p>Works best in Chrome, Firefox, or Edge. Requires microphone access.</p>
        </div>
      </div>
    </div>
  );
}
