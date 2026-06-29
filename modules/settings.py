from pathlib import Path

# Record until you press Enter again.
# Set this to a number, such as 8, if you want fixed-length recordings.
RECORD_SECONDS = None

# Audio sample rate.
# The audio emotion model expects 16 kHz speech audio.
SAMPLE_RATE = 16000

# Where recordings will be saved.
RECORDINGS_FOLDER = Path("data") / "recordings"

# Where reviewed LLM responses and feedback will be stored.
RAG_DATABASE_PATH = Path("data") / "response_memory.sqlite3"

# Number of similar reviewed examples to include in each LLM prompt.
RAG_K_NEIGHBORS = 3

# Keep this off while response quality is being tuned.
# Feedback can still be saved, but examples will not be sent to the LLM.
USE_RAG_EXAMPLES = False

# Number of previous session messages sent to the LLM.
# This resets every time the program starts.
MAX_SESSION_MESSAGES = 8

# Speech-to-text model.
# tiny.en is faster and lighter for beginners.
WHISPER_MODEL_SIZE = "tiny.en"

# Keep this off for short emotional speech clips.
# VAD can accidentally drop quiet or monotone speech.
USE_WHISPER_VAD = False

# Text emotion model.
# MIT licensed, GoEmotions-based, 28 labels.
TEXT_EMOTION_MODEL_NAME = "SamLowe/roberta-base-go_emotions"

# Audio emotion model.
# Apache-2.0 licensed, Wav2Vec2-based.
AUDIO_EMOTION_MODEL_NAME = "superb/wav2vec2-base-superb-er"

# How many emotion results to show.
TOP_TEXT_EMOTIONS = 5
TOP_AUDIO_EMOTIONS = 4

# Audio emotion calibration.
# The voice model only has four labels and can over-read neutral speech.
AUDIO_STRONG_CONFIDENCE = 0.65
AUDIO_NEUTRAL_MARGIN = 0.20
AUDIO_FLAT_PITCH_VARIATION = 18

# LLM response generation.
# "ollama" is local/free if Ollama is installed and running.
# Use "openai" for an OpenAI-compatible chat completions endpoint.
LLM_PROVIDER = "ollama"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
# Smaller local model for faster responses.
# Install it once with: ollama pull llama3.2:1b
OLLAMA_MODEL_NAME = "llama3.2:1b"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_MODEL_NAME = "gpt-4o-mini"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
LLM_TEMPERATURE = 0.7
# Set to a number to cap response length, or None to let the LLM decide.
LLM_MAX_TOKENS = None
LLM_TIMEOUT_SECONDS = 180

# Spoken response generation.
# Install with: pip install piper-tts
# Download the voice once with:
# python -m piper.download_voices --data-dir data/piper_voices en_US-lessac-medium
ENABLE_VOICE_REPLY = True
PIPER_VOICE_NAME = "en_US-lessac-medium"
PIPER_DATA_DIR = Path("data") / "piper_voices"
PIPER_OUTPUT_FOLDER = Path("data") / "tts"
