from modules.settings import (
    AUDIO_FLAT_PITCH_VARIATION,
    AUDIO_NEUTRAL_MARGIN,
    AUDIO_STRONG_CONFIDENCE,
)


def _sort_scores(scores):
    return sorted(
        scores,
        key=lambda item: item["score"],
        reverse=True
    )


def calibrate_audio_emotion(audio_emotion, speech_patterns):
    """
    Softens non-neutral audio emotion predictions when tone evidence is weak.

    The audio model is useful as a tone signal, but it only predicts four
    classes. This calibration keeps it from over-claiming joy, anger, or
    sadness when the voice measurements look fairly flat or uncertain.
    """

    if not audio_emotion:
        return audio_emotion

    score_by_label = {
        item["label"]: float(item["score"])
        for item in audio_emotion
    }
    raw_score_by_label = dict(score_by_label)

    top_item = _sort_scores(audio_emotion)[0]
    top_label = top_item["label"]
    top_score = float(top_item["score"])
    neutral_score = score_by_label.get("neutral", 0.0)
    pitch_variation = speech_patterns.get("pitch_variation")

    flat_voice = (
        pitch_variation is not None
        and pitch_variation < AUDIO_FLAT_PITCH_VARIATION
    )
    low_confidence = top_score < AUDIO_STRONG_CONFIDENCE
    neutral_close = top_score - neutral_score < AUDIO_NEUTRAL_MARGIN

    note = ""

    if top_label != "neutral" and (low_confidence or neutral_close or flat_voice):
        score_by_label[top_label] = top_score * 0.65
        score_by_label["neutral"] = max(neutral_score, min(0.95, top_score + 0.05))
        note = (
            "Audio emotion softened because the tone signal looked neutral, "
            "flat, or not confident enough."
        )

    calibrated_scores = []

    for item in audio_emotion:
        label = item["label"]
        calibrated_scores.append(
            {
                "label": label,
                "score": round(score_by_label[label], 3),
                "raw_score": round(raw_score_by_label[label], 3),
            }
        )

    calibrated_scores = _sort_scores(calibrated_scores)

    if note:
        calibrated_scores[0]["calibration_note"] = note

    return calibrated_scores
