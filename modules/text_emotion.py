from threading import Lock

from modules.settings import TEXT_EMOTION_MODEL_NAME, TOP_TEXT_EMOTIONS


_text_emotion_classifier = None
_text_emotion_lock = Lock()


def get_text_emotion_classifier():
    """
    Loads the text emotion model only once.
    """

    global _text_emotion_classifier

    if _text_emotion_classifier is None:
        with _text_emotion_lock:
            if _text_emotion_classifier is None:
                from transformers import pipeline

                _text_emotion_classifier = pipeline(
                    task="text-classification",
                    model=TEXT_EMOTION_MODEL_NAME,
                    top_k=None,
                    function_to_apply="sigmoid"
                )

    return _text_emotion_classifier


def detect_text_emotion(text):
    """
    Predicts emotions from written text.

    Args:
        text: The transcript from the speech-to-text model.

    Returns:
        A dictionary with the top emotion and top emotion scores.
    """

    if text.strip() == "":
        return {
            "label": "unknown",
            "score": 0.0,
            "top_scores": []
        }

    classifier = get_text_emotion_classifier()

    raw_results = classifier(text)

    # Sometimes Hugging Face returns a list.
    # Sometimes it returns a list inside a list.
    # This handles both cases safely.
    if len(raw_results) > 0 and isinstance(raw_results[0], list):
        scores = raw_results[0]
    else:
        scores = raw_results

    scores = sorted(
        scores,
        key=lambda item: item["score"],
        reverse=True
    )

    clean_scores = []

    for item in scores[:TOP_TEXT_EMOTIONS]:
        clean_scores.append(
            {
                "label": item["label"].lower(),
                "score": round(float(item["score"]), 3)
            }
        )

    return {
        "label": clean_scores[0]["label"],
        "score": clean_scores[0]["score"],
        "top_scores": clean_scores,
        "raw_label": scores[0]["label"].lower(),
        "raw_score": round(float(scores[0]["score"]), 3)
    }
