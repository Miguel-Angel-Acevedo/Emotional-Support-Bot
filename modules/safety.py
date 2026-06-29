def contains_crisis_language(text):
    """
    Checks for simple crisis/self-harm phrases.

    This is only a basic safety layer.
    It is not a complete mental-health safety system.
    """

    lower_text = text.lower()

    crisis_phrases = [
        "kill myself",
        "suicide",
        "end my life",
        "hurt myself",
        "i want to die",
        "i don't want to live",
        "i do not want to live"
    ]

    for phrase in crisis_phrases:
        if phrase in lower_text:
            return True

    return False