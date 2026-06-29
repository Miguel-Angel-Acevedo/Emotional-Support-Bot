import numpy as np

from modules.settings import SAMPLE_RATE
from modules.audio_utils import load_audio


def _estimate_pitch(audio_data, sample_rate, rms_values):
    """
    Estimates pitch with a faster algorithm than librosa.pyin.
    """

    try:
        import librosa

        pitch_values = librosa.yin(
            audio_data,
            fmin=65,
            fmax=400,
            sr=sample_rate,
            frame_length=2048,
            hop_length=512
        )

        if len(rms_values) == len(pitch_values) and len(rms_values) > 0:
            energy_threshold = float(np.percentile(rms_values, 45))
            pitch_values = pitch_values[rms_values > energy_threshold]

        pitch_values = pitch_values[
            (pitch_values >= 65)
            & (pitch_values <= 400)
            & np.isfinite(pitch_values)
        ]

        if len(pitch_values) == 0:
            return None, None

        return float(np.mean(pitch_values)), float(np.std(pitch_values))

    except Exception:
        return None, None


def extract_speech_patterns(audio_source, transcript, sample_rate=None):
    """
    Extracts basic speech pattern measurements.

    Args:
        audio_source: Either the saved WAV path or a loaded audio array.
        transcript: The text from the speech-to-text model.
        sample_rate: Required when audio_source is already an audio array.

    Returns:
        A dictionary of speech measurements.
    """

    if sample_rate is None:
        audio_data, sample_rate = load_audio(audio_source, target_sample_rate=SAMPLE_RATE)
    else:
        audio_data = audio_source

    import librosa

    duration_seconds = len(audio_data) / sample_rate

    # RMS energy is a simple loudness/intensity measurement.
    rms_values = librosa.feature.rms(
        y=audio_data,
        frame_length=1024,
        hop_length=512
    )[0]

    if len(rms_values) > 0:
        average_energy = float(np.mean(rms_values))
    else:
        average_energy = 0.0

    # Find the parts of the audio that are not silent.
    non_silent_intervals = librosa.effects.split(
        audio_data,
        top_db=30
    )

    speech_seconds = 0.0

    for start, end in non_silent_intervals:
        speech_seconds += (end - start) / sample_rate

    if duration_seconds > 0:
        speech_ratio = speech_seconds / duration_seconds
    else:
        speech_ratio = 0.0

    silence_seconds = duration_seconds - speech_seconds

    average_pitch, pitch_variation = _estimate_pitch(
        audio_data,
        sample_rate,
        rms_values
    )

    words = transcript.split()
    word_count = len(words)

    if speech_seconds > 0:
        words_per_minute = (word_count / speech_seconds) * 60
    else:
        words_per_minute = None

    return {
        "duration_seconds": round(duration_seconds, 2),
        "speech_seconds": round(speech_seconds, 2),
        "silence_seconds": round(silence_seconds, 2),
        "speech_ratio": round(float(speech_ratio), 2),
        "average_energy": round(average_energy, 4),
        "average_pitch_hz": None if average_pitch is None else round(average_pitch, 2),
        "pitch_variation": None if pitch_variation is None else round(pitch_variation, 2),
        "word_count": word_count,
        "words_per_minute": None if words_per_minute is None else round(words_per_minute, 2)
    }
