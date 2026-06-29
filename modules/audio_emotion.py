from threading import Lock

from modules.settings import AUDIO_EMOTION_MODEL_NAME, SAMPLE_RATE, TOP_AUDIO_EMOTIONS
from modules.audio_utils import load_audio


_audio_emotion_classifier = None
_audio_emotion_lock = Lock()


def get_audio_emotion_classifier():
    """
    Loads the audio emotion model only once.
    """

    global _audio_emotion_classifier

    if _audio_emotion_classifier is None:
        with _audio_emotion_lock:
            if _audio_emotion_classifier is None:
                from transformers import pipeline

                _audio_emotion_classifier = pipeline(
                    task="audio-classification",
                    model=AUDIO_EMOTION_MODEL_NAME
                )

    return _audio_emotion_classifier


def detect_audio_emotion(audio_source, sample_rate=None):
    """
    Predicts emotion from the voice audio.

    Args:
        audio_source: Either the saved WAV path or a loaded audio array.
        sample_rate: Required when audio_source is already an audio array.

    Returns:
        A list of the top audio emotion predictions.
    """

    classifier = get_audio_emotion_classifier()

    if sample_rate is None:
        audio_data, sample_rate = load_audio(audio_source, target_sample_rate=SAMPLE_RATE)
    else:
        audio_data = audio_source

    raw_results = classifier(
        {
            "array": audio_data,
            "sampling_rate": sample_rate
        },
        top_k=TOP_AUDIO_EMOTIONS
    )

    label_map = {
        "ang": "anger",
        "hap": "joy",
        "neu": "neutral",
        "sad": "sadness"
    }

    clean_results = []

    for item in raw_results:
        raw_label = item["label"].lower()
        clean_label = label_map.get(raw_label, raw_label)

        clean_results.append(
            {
                "label": clean_label,
                "score": round(float(item["score"]), 3)
            }
        )

    return clean_results
