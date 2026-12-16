# `stt` — Provider-Agnostic Speech-to-Text Library

Editable subproject of the `MunimAI` `uv` workspace providing a clean, modular Speech-to-Text pipeline for **Hindi, English, and Hinglish** audio.

## Key Features

- **Fluid, implementer-supplied providers**: Zero vendor lock-in. Implement `STTProvider` or `AsyncSTTProvider` (structural `Protocol`, no inheritance required), wrap a function via `CallableSTTProvider` / `AsyncCallableSTTProvider`, chain fallbacks with `FallbackSTTProvider`, or manage providers dynamically through `ProviderRegistry`.
- **Guaranteed Roman-script output**: Always returns clean Roman text in **Hinglish** or **pure English** (`OutputStyle.HINGLISH` / `OutputStyle.PURE_ENGLISH`). Devanagari Hindi or mixed Devanagari + Latin transcripts from any provider are automatically transliterated to readable Roman Hinglish using Hindi schwa-deletion rules (or a custom pluggable `Romanizer`).
- **Calibrated confidence score**: Produces a normalized `confidence` float in `[0.0, 1.0]` with transparent `confidence_source` tracking (provider score, duration-weighted segment scores, word scores, or log-probability conversion) plus an `is_confident` threshold helper.
- **Audio preprocessing**: Accepts file paths, raw bytes, binary streams, or `AudioPayload`. Detects audio formats via magic bytes (`WAV`, `OGG`, `OPUS`, `MP3`, `M4A`, `FLAC`, `WEBM`), applies pure-Python WAV/PCM normalization (mono downmix, linear resampling, silence trimming, peak normalization), and passes compressed formats (e.g. WhatsApp OGG/Opus voice notes) through cleanly.
- **Sync & Async APIs**: Use `engine.transcribe(...)` or `await engine.atranscribe(...)`.
- **TOML configuration ready**: Load settings directly from `config/stt.toml` via `STTConfig.from_toml(...)` or `STTEngine.from_toml(...)`.

## Installation as an Editable Library

### In another `uv` workspace or project (local path)

Run from the consuming project root:

```bash
uv add --editable ../MunimAI/stt
```

Or declare it manually in the consuming project's `pyproject.toml`:

```toml
[project]
dependencies = ["stt"]

[tool.uv.sources]
stt = { path = "../MunimAI/stt", editable = true }
```

### In a sibling subproject inside the `MunimAI` `uv` workspace

```toml
[project]
dependencies = ["stt"]

[tool.uv.sources]
stt = { workspace = true }
```

### With standard `pip`

```bash
pip install -e ../MunimAI/stt
```

## Quick Start

```python
from stt import AudioPayload, ProviderTranscript, STTEngine, TranscriptionOptions


class MyCustomSTTProvider:
    """Any class matching the STTProvider protocol works without inheritance."""

    @property
    def name(self) -> str:
        return "my-provider"

    def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        # Call Whisper, Sarvam AI, Deepgram, Gemini, Google STT, etc.
        return ProviderTranscript(
            text="रमेश को 500 रुपये दे दिए",
            confidence=0.92,
            language="hi-en",
        )


engine = STTEngine(provider=MyCustomSTTProvider())
result = engine.transcribe("voice_note.wav")

print(result.text)  # "ramesh ko 500 rupaye de diye"
print(result.confidence)  # 0.92
print(result.output_style)  # OutputStyle.HINGLISH
print(result.detected_language)  # Language.HINGLISH
print(result.is_confident)  # True
```

### Swapping Providers Fluidly

```python
# Swap in place
engine.set_provider(another_provider)

# Immutable view for a different provider
alt_engine = engine.with_provider(another_provider)

# Per-call override
result = engine.transcribe(audio_bytes, provider=one_off_provider)
```
