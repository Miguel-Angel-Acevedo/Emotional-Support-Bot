from threading import Lock

from faster_whisper import WhisperModel

from modules.settings import USE_WHISPER_VAD, WHISPER_MODEL_SIZE


_whisper_model = None
_whisper_lock = Lock()


def get_whisper_model():
    """
    Loads the Whisper model only once.

    The first time this runs, it loads the model.
    After that, it reuses the model so the program is smoother.
    """

    global _whisper_model

    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                _whisper_model = WhisperModel(
                    WHISPER_MODEL_SIZE,
                    device="cpu",
                    compute_type="int8"
                )

    return _whisper_model


def transcribe_audio(audio_path):
    """
    Converts speech audio into text.

    Args:
        audio_path: The location of the saved WAV file.

    Returns:
        A dictionary with transcript information.
    """

    model = get_whisper_model()

    transcribe_options = {
        "beam_size": 1,
        "best_of": 1,
        "temperature": 0.0,
        "language": "en",
        "condition_on_previous_text": False,
        "vad_filter": USE_WHISPER_VAD,
    }

    if USE_WHISPER_VAD:
        transcribe_options["vad_parameters"] = {
            "min_silence_duration_ms": 500
        }

    segments, info = model.transcribe(audio_path, **transcribe_options)

    transcript_parts = []

    for segment in segments:
        transcript_parts.append(segment.text.strip())

    transcript = " ".join(transcript_parts).strip()

    language_probability = info.language_probability

    if language_probability is None:
        language_probability = 0.0

    return {
        "text": transcript,
        "language": info.language,
        "language_probability": round(float(language_probability), 3)
    }
