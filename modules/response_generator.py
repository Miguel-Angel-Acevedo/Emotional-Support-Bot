from modules.llm_client import LLMError, generate_llm_response
from modules.llm_prompt import SYSTEM_PROMPT, build_response_prompt
from modules.rag_memory import ResponseMemory
from modules.safety import contains_crisis_language
from modules.settings import USE_RAG_EXAMPLES


META_PREFIXES = (
    "based on the transcript",
    "based on the text emotion",
    "based on the model",
    "based on the evidence",
    "based on the supporting evidence",
    "based on the transcript and supporting evidence",
    "i'm confident",
    "i am confident",
)


def _print_generation_progress(chunk):
    print(".", end="", flush=True)


def _clean_response_text(response_text):
    """
    Removes model-facing preambles that should not be shown to the user.
    """

    paragraphs = [
        paragraph.strip()
        for paragraph in response_text.strip().splitlines()
        if paragraph.strip()
    ]

    while paragraphs:
        first_paragraph = paragraphs[0].lower()

        if first_paragraph.startswith(META_PREFIXES):
            paragraphs.pop(0)
        else:
            break

    cleaned_text = "\n\n".join(paragraphs).strip()

    return cleaned_text or response_text.strip()


def _looks_like_unneeded_refusal(response_text):
    lower_text = response_text.lower()
    refusal_phrases = [
        "i can't provide advice",
        "i cannot provide advice",
        "i can't help with",
        "i cannot help with",
        "i'm not able to provide",
        "i am not able to provide",
    ]

    return any(phrase in lower_text for phrase in refusal_phrases)


def _build_refusal_retry_prompt(llm_prompt):
    return f"""
{llm_prompt}

Important correction:
The previous draft refused to help. This is an ordinary emotional support request, not a crisis request.
Do not refuse.
Give direct, practical, supportive advice that fits the speaker's situation.
Offer 2 to 3 small next steps or communication suggestions, then optionally ask one gentle follow-up question.
Write only the final supportive response.
""".strip()


def create_supportive_response(transcript, text_emotion, audio_emotion, speech_patterns, session_messages=None):
    """
    Creates a dynamic LLM response using transcript, model outputs, and RAG memory.
    """

    if USE_RAG_EXAMPLES:
        memory = ResponseMemory()
        similar_examples = memory.retrieve_similar_examples(
            transcript=transcript,
            text_emotion=text_emotion,
            audio_emotion=audio_emotion
        )
    else:
        similar_examples = []
    llm_prompt = build_response_prompt(
        transcript=transcript,
        text_emotion=text_emotion,
        audio_emotion=audio_emotion,
        speech_patterns=speech_patterns,
        similar_examples=similar_examples,
        session_messages=session_messages
    )

    try:
        print("  LLM is generating", end="", flush=True)
        response_text = generate_llm_response(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=llm_prompt,
            # The prompt already includes compact session context. Sending the
            # same history twice makes small local models more likely to repeat it.
            session_messages=None,
            progress_callback=_print_generation_progress
        )
        response_text = _clean_response_text(response_text)

        if (
            _looks_like_unneeded_refusal(response_text)
            and not contains_crisis_language(transcript)
        ):
            print(" retrying", end="", flush=True)
            response_text = generate_llm_response(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=_build_refusal_retry_prompt(llm_prompt),
                session_messages=None,
                progress_callback=_print_generation_progress
            )
            response_text = _clean_response_text(response_text)

        print()
        error_message = None

    except LLMError as error:
        print()
        response_text = (
            "I could not generate a dynamic LLM response because the configured LLM "
            f"provider is not available. Details: {error}"
        )
        error_message = str(error)

    return {
        "text": response_text,
        "llm_prompt": llm_prompt,
        "similar_examples": similar_examples,
        "llm_error": error_message,
    }
