import numpy as np
import soundfile as sf

from modules.settings import SAMPLE_RATE


def load_audio(audio_path, target_sample_rate=SAMPLE_RATE):
    """
    Loads a WAV file once and returns mono float32 audio.
    """

    audio_data, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=False
    )

    if getattr(audio_data, "ndim", 1) > 1:
        audio_data = np.mean(audio_data, axis=1).astype("float32")

    if sample_rate != target_sample_rate:
        import librosa

        audio_data = librosa.resample(
            y=audio_data,
            orig_sr=sample_rate,
            target_sr=target_sample_rate
        ).astype("float32")
        sample_rate = target_sample_rate

    return audio_data, sample_rate
