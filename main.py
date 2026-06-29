import time

from modules.audio_emotion import detect_audio_emotion
from modules.audio_utils import load_audio
from modules.emotion_calibration import calibrate_audio_emotion
from modules.model_warmup import start_model_warmup
from modules.record_audio import record_to_wav
from modules.response_generator import create_supportive_response
from modules.rag_memory import ResponseMemory
from modules.safety import contains_crisis_language
from modules.session_memory import SessionMemory
from modules.settings import RECORD_SECONDS
from modules.speech_patterns import extract_speech_patterns
from modules.speech_to_text import transcribe_audio
from modules.text_emotion import detect_text_emotion
from modules.voice_reply import VoiceReplyError, speak_response


def print_section(title):
    """
    Prints a clean section title.
    """

    print()
    print("=" * 50)
    print(title)
    print("=" * 50)


def print_step(message):
    print()
    print(f"> {message}", flush=True)
    return time.monotonic()


def print_step_done(started_at):
    elapsed_seconds = time.monotonic() - started_at
    print(f"  Done in {elapsed_seconds:.1f}s", flush=True)


def format_score(score):
    return f"{score:.3f}".rstrip("0").rstrip(".")


def format_optional_number(value, suffix=""):
    if value is None:
        return "unknown"

    return f"{value}{suffix}"


def print_top_scores(title, scores):
    print(f"{title}:")

    for item in scores:
        raw_score = item.get("raw_score")

        if raw_score is None or raw_score == item["score"]:
            print(f"  - {item['label']}: {format_score(item['score'])}")
        else:
            print(
                f"  - {item['label']}: {format_score(item['score'])} "
                f"(raw {format_score(raw_score)})"
            )


def print_analysis_result(transcript, text_emotion, audio_emotion, speech_patterns, response_data):
    response_text = response_data["text"]
    similar_examples = response_data.get("similar_examples", [])

    print_section("Result")

    print("Transcript:")
    print(transcript)

    print()
    print("Emotion summary:")
    print(f"  Text:  {text_emotion['label']} ({format_score(text_emotion['score'])})")
    print(f"  Audio: {audio_emotion[0]['label']} ({format_score(audio_emotion[0]['score'])})")

    if text_emotion.get("context_note"):
        print()
        print("Context:")
        print(f"  {text_emotion['context_note']}")

    if similar_examples:
        print()
        print(f"Memory: used {len(similar_examples)} similar reviewed example(s).")

    audio_note = audio_emotion[0].get("calibration_note")

    if audio_note:
        print()
        print("Audio calibration:")
        print(f"  {audio_note}")

    print()
    print_top_scores("Top text scores", text_emotion["top_scores"])
    print()
    print_top_scores("Top audio scores", audio_emotion)

    print()
    print("Speech:")
    print(
        "  "
        f"{speech_patterns['duration_seconds']}s recorded, "
        f"{speech_patterns['speech_seconds']}s speech, "
        f"{format_optional_number(speech_patterns['words_per_minute'], ' wpm')}"
    )

    print_section("Supportive Response")
    print(response_text)


def play_voice_reply(response_text):
    step_started = print_step("Speaking response")

    try:
        voice_path = speak_response(response_text)

        if voice_path is None:
            print("  Voice reply is turned off.", flush=True)
        else:
            print(f"  Played voice response from: {voice_path}", flush=True)

    except VoiceReplyError as error:
        print(f"  {error}", flush=True)

    print_step_done(step_started)


def collect_response_feedback():
    print_section("Feedback")
    print("This feedback is saved for future RAG examples.")

    rating = input("Was this response helpful? (y/n/skip): ").strip().lower()

    if rating in {"y", "yes"}:
        notes = input("Optional note about what worked well: ").strip()
        return "helpful", notes

    if rating in {"n", "no"}:
        notes = input("What should the bot do differently next time? ").strip()
        return "needs_work", notes

    return "skipped", ""


def save_response_feedback(
    transcript,
    text_emotion,
    audio_emotion,
    speech_patterns,
    response_data,
    feedback_rating,
    feedback_notes,
):
    memory = ResponseMemory()
    memory.save_interaction(
        transcript=transcript,
        text_emotion=text_emotion,
        audio_emotion=audio_emotion,
        speech_patterns=speech_patterns,
        similar_examples=response_data.get("similar_examples", []),
        llm_prompt=response_data["llm_prompt"],
        llm_response=response_data["text"],
        feedback_rating=feedback_rating,
        feedback_notes=feedback_notes
    )

    if feedback_rating == "skipped":
        print("Saved interaction without feedback.")
    else:
        print("Feedback saved for future RAG prompts.")


def run_one_analysis(session_memory):
    """
    Runs one full voice emotion analysis.
    """

    audio_path = record_to_wav(seconds=RECORD_SECONDS)

    step_started = print_step("Transcribing audio")
    transcription = transcribe_audio(audio_path)
    print_step_done(step_started)
    transcript = transcription["text"]

    if transcript.strip() == "":
        print()
        print("I could not understand speech from the recording.")
        print("Try speaking closer to the microphone or reducing background noise.")
        return

    if contains_crisis_language(transcript):
        print_section("Supportive Response")
        print(
            "I'm really sorry you're feeling this way. "
            "You deserve immediate support. If you might be in danger right now, "
            "please contact emergency services or a crisis hotline in your area."
        )
        return

    step_started = print_step("Scoring text emotion")
    text_emotion = detect_text_emotion(transcript)
    print_step_done(step_started)

    step_started = print_step("Loading recorded audio")
    audio_data, sample_rate = load_audio(audio_path)
    print_step_done(step_started)

    step_started = print_step("Scoring audio emotion")
    raw_audio_emotion = detect_audio_emotion(audio_data, sample_rate=sample_rate)
    print_step_done(step_started)

    step_started = print_step("Measuring speech patterns")
    speech_patterns = extract_speech_patterns(audio_data, transcript, sample_rate=sample_rate)
    audio_emotion = calibrate_audio_emotion(raw_audio_emotion, speech_patterns)
    print_step_done(step_started)

    step_started = print_step("Sending prompt to LLM")
    response_data = create_supportive_response(
        transcript=transcript,
        text_emotion=text_emotion,
        audio_emotion=audio_emotion,
        speech_patterns=speech_patterns,
        session_messages=session_memory.get_messages()
    )
    print_step_done(step_started)

    print_analysis_result(
        transcript=transcript,
        text_emotion=text_emotion,
        audio_emotion=audio_emotion,
        speech_patterns=speech_patterns,
        response_data=response_data
    )

    if response_data.get("llm_error"):
        print()
        print("LLM generation failed, so this interaction was not saved for RAG feedback.")
        return

    play_voice_reply(response_data["text"])

    session_memory.add_turn(
        user_text=transcript,
        assistant_text=response_data["text"]
    )

    feedback_rating, feedback_notes = collect_response_feedback()
    save_response_feedback(
        transcript=transcript,
        text_emotion=text_emotion,
        audio_emotion=audio_emotion,
        speech_patterns=speech_patterns,
        response_data=response_data,
        feedback_rating=feedback_rating,
        feedback_notes=feedback_notes
    )


def main():
    """
    Main program loop.
    """

    print_section("Voice Emotion Support Bot")
    session_memory = SessionMemory()
    print("Starting model warm-up in the background.")
    start_model_warmup()
    if RECORD_SECONDS is None:
        print("Press Enter to start recording.")
        print("Press Enter again when you are done speaking.")
    else:
        print(f"Press Enter to record for {RECORD_SECONDS} seconds.")
    print("Type q and press Enter to quit.")

    while True:
        user_choice = input("\nPress Enter to record, or type q to quit: ").strip().lower()

        if user_choice in ["q", "quit", "exit"]:
            print("Goodbye.")
            break

        try:
            run_one_analysis(session_memory)

        except KeyboardInterrupt:
            print("\nStopped by user.")
            break

        except Exception as error:
            print()
            print("Something went wrong.")
            print("Error message:", error)
            print("Check that your microphone works and your packages are installed correctly.")


if __name__ == "__main__":
    main()
