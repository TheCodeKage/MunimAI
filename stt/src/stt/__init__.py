"""Provider-agnostic Speech-to-Text (STT) library for Hindi, English, and Hinglish.

Returns Roman-script transcripts (Hinglish or pure English) paired with calibrated
confidence scores while keeping the underlying STT provider completely fluid and
supplied by the library implementer.
"""

from importlib.metadata import PackageNotFoundError, version

from stt.config import PostprocessingConfig, PreprocessingConfig, STTConfig
from stt.engine import STTEngine
from stt.exceptions import (
    AudioPreprocessingError,
    ConfigurationError,
    PostprocessingError,
    ProviderError,
    ProviderNotConfiguredError,
    STTError,
    UnsupportedAudioFormatError,
)
from stt.models import (
    AudioFormat,
    AudioInput,
    AudioPayload,
    ConfidenceSource,
    Language,
    OutputStyle,
    ProviderTranscript,
    TranscriptionOptions,
    TranscriptionResult,
    TranscriptSegment,
    WordTiming,
)
from stt.postprocessing import (
    DEFAULT_HINGLISH_MARKERS,
    DefaultTranscriptPostprocessor,
    DevanagariRomanizer,
    ProcessedTranscript,
    Romanizer,
    TranscriptPostprocessor,
    classify_language_and_style,
    contains_devanagari,
    normalize_roman_text,
    resolve_confidence,
)
from stt.preprocessing import (
    AudioPreprocessor,
    DefaultAudioPreprocessor,
    PassthroughAudioPreprocessor,
    detect_audio_format,
    load_audio,
)
from stt.providers import (
    AnySTTProvider,
    AsyncCallableSTTProvider,
    AsyncFallbackSTTProvider,
    AsyncSTTProvider,
    BaseAsyncSTTProvider,
    BaseSTTProvider,
    CallableSTTProvider,
    FallbackSTTProvider,
    ProviderRegistry,
    STTProvider,
)

try:
    __version__ = version("stt")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "DEFAULT_HINGLISH_MARKERS",
    "AnySTTProvider",
    "AsyncCallableSTTProvider",
    "AsyncFallbackSTTProvider",
    "AsyncSTTProvider",
    "AudioFormat",
    "AudioInput",
    "AudioPayload",
    "AudioPreprocessingError",
    "AudioPreprocessor",
    "BaseAsyncSTTProvider",
    "BaseSTTProvider",
    "CallableSTTProvider",
    "ConfidenceSource",
    "ConfigurationError",
    "DefaultAudioPreprocessor",
    "DefaultTranscriptPostprocessor",
    "DevanagariRomanizer",
    "FallbackSTTProvider",
    "Language",
    "OutputStyle",
    "PassthroughAudioPreprocessor",
    "PostprocessingConfig",
    "PostprocessingError",
    "PreprocessingConfig",
    "ProcessedTranscript",
    "ProviderError",
    "ProviderNotConfiguredError",
    "ProviderRegistry",
    "ProviderTranscript",
    "Romanizer",
    "STTConfig",
    "STTEngine",
    "STTError",
    "STTProvider",
    "TranscriptPostprocessor",
    "TranscriptSegment",
    "TranscriptionOptions",
    "TranscriptionResult",
    "UnsupportedAudioFormatError",
    "WordTiming",
    "__version__",
    "classify_language_and_style",
    "contains_devanagari",
    "detect_audio_format",
    "load_audio",
    "normalize_roman_text",
    "resolve_confidence",
]
