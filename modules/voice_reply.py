import subprocess
import sys
from datetime import datetime

import sounddevice as sd
import soundfile as sf

from modules.settings import (
    ENABLE_VOICE_REPLY,
    PIPER_DATA_DIR,
    PIPER_OUTPUT_FOLDER,
    PIPER_VOICE_NAME,
)


class VoiceReplyError(Exception):
    pass


METADATA_PREFIXES = (
    "transcript",
    "emotion summary",
    "text:",
    "audio:",
    "context",
    "audio calibration",
    "top text scores",
    "top audio scores",
    "speech",
    "memory",
    "feedback",
    "was this response helpful",
)


def _piper_voice_files_exist():
    model_path = PIPER_DATA_DIR / f"{PIPER_VOICE_NAME}.onnx"
    config_path = PIPER_DATA_DIR / f"{PIPER_VOICE_NAME}.onnx.json"

    return model_path.exists() and config_path.exists()


def _setup_message():
    return (
        "Voice reply skipped. To enable Piper, run these commands in your project venv:\n"
        "  pip install piper-tts\n"
        f"  python -m piper.download_voices --data-dir {PIPER_DATA_DIR} {PIPER_VOICE_NAME}"
    )


def _create_tts_path():
    PIPER_OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    return PIPER_OUTPUT_FOLDER / f"response_{timestamp}.wav"


def _remove_console_metadata(text):
    """
    Keeps Piper from reading analysis sections if a full console block is passed in.
    """

    text = str(text).strip()

    if "Supportive Response" in text:
        text = text.split("Supportive Response", maxsplit=1)[1]

    lines = []

    for raw_line in text.splitlines():
        line = raw_line.strip()

        if not line:
            continue

        if set(line) <= {"="}:
            continue

        line_key = line.lower().rstrip(":")

        if any(line_key.startswith(prefix) for prefix in METADATA_PREFIXES):
            continue

        if line.startswith("- ") and ":" in line:
            continue

        lines.append(line)

    return " ".join(lines).strip()


def prepare_spoken_text(text):
    spoken_text = _remove_console_metadata(text)

    if not spoken_text:
        raise VoiceReplyError("Voice reply skipped because there was no response text to read.")

    return spoken_text


def synthesize_with_piper(text):
    if not _piper_voice_files_exist():
        raise VoiceReplyError(_setup_message())

    spoken_text = prepare_spoken_text(text)
    output_path = _create_tts_path()
    command = [
        sys.executable,
        "-m",
        "piper",
        "-m",
        PIPER_VOICE_NAME,
        "--data-dir",
        str(PIPER_DATA_DIR),
        "-f",
        str(output_path),
        "--",
        spoken_text,
    ]

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )

    except subprocess.CalledProcessError as error:
        details = (error.stderr or error.stdout or str(error)).strip()
        raise VoiceReplyError(f"Voice reply skipped. Piper failed: {details}") from error

    return output_path


def play_wav(path):
    audio_data, sample_rate = sf.read(path, dtype="float32")
    sd.play(audio_data, sample_rate)
    sd.wait()


def speak_response(text):
    if not ENABLE_VOICE_REPLY:
        return None

    output_path = synthesize_with_piper(text)
    play_wav(output_path)

    return output_path
