import time
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf

from modules.settings import RECORDINGS_FOLDER, SAMPLE_RATE


def _create_recording_path():
    RECORDINGS_FOLDER.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return RECORDINGS_FOLDER / f"recording_{timestamp}.wav"


def _collect_streamed_audio(stop_when_done):
    audio_chunks = []

    def save_chunk(indata, frames, time_info, status):
        if status:
            print("Microphone warning:", status)

        audio_chunks.append(indata.copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=save_chunk
    ):
        started_at = time.monotonic()
        stop_reason = stop_when_done(started_at)

    captured_seconds = time.monotonic() - started_at

    if audio_chunks:
        audio_data = np.concatenate(audio_chunks, axis=0)
    else:
        audio_data = np.zeros((0, 1), dtype="float32")

    return audio_data, captured_seconds, stop_reason


def _record_until_enter(audio_path):
    print("\nRecording. Speak naturally.")

    def stop_when_done(started_at):
        input("Press Enter when you are done speaking: ")
        return "enter"

    audio_data, captured_seconds, stop_reason = _collect_streamed_audio(stop_when_done)

    sf.write(str(audio_path), audio_data, SAMPLE_RATE)
    print(f"Captured about {captured_seconds:.1f} seconds of audio.")


def _record_fixed_duration(audio_path, seconds):
    print(f"\nRecording for {seconds} seconds. Speak now...")

    def stop_when_done(started_at):
        while time.monotonic() - started_at < seconds:
            time.sleep(0.05)
        return "duration"

    audio_data, captured_seconds, stop_reason = _collect_streamed_audio(stop_when_done)

    sf.write(str(audio_path), audio_data, SAMPLE_RATE)
    print(f"Captured about {captured_seconds:.1f} seconds of audio.")


def record_to_wav(seconds=None):
    """
    Records audio from the microphone and saves it as a WAV file.

    Args:
        seconds: Fixed recording length. Use None to record until Enter.
    Returns:
        The path to the saved WAV file.
    """

    audio_path = _create_recording_path()

    if seconds is None:
        _record_until_enter(audio_path)
    else:
        _record_fixed_duration(audio_path, seconds=seconds)

    print(f"Recording saved to: {audio_path}")

    return str(audio_path)
