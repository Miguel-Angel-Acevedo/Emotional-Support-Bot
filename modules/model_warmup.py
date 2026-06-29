from threading import Thread


def _warm_up_models():
    """
    Loads slow models in the background while the user is at the prompt.
    """

    try:
        from modules.speech_to_text import get_whisper_model
        from modules.text_emotion import get_text_emotion_classifier
        from modules.audio_emotion import get_audio_emotion_classifier

        get_whisper_model()
        get_text_emotion_classifier()
        get_audio_emotion_classifier()

    except Exception as error:
        print("Model warm-up skipped:", error)


def start_model_warmup():
    thread = Thread(target=_warm_up_models, daemon=True)
    thread.start()
    return thread
