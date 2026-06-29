import json
import re

MAX_EXAMPLE_CHARS = 500


SYSTEM_PROMPT = """
You write short supportive responses for a voice emotion support prototype.
You are not a therapist, doctor, or crisis counselor.
You can give everyday emotional support, coping suggestions, communication tips, and help choosing small next steps.
Normal stress, school pressure, family conflict, disappointment, confusion, and asking how to calm a conversation are in scope.
Do not refuse to help with ordinary emotional support or ordinary relationship communication advice.
Only move toward crisis or in-person support language when the transcript shows self-harm, suicide, violence, abuse, immediate danger, or a serious medical/legal emergency.
Use the transcript as the main source of truth.
Use prior session messages only for continuity, not as stronger evidence than the newest transcript.
Treat prior session messages as the same ongoing conversation with the same speaker.
Treat model emotion labels as hints, not facts.
Treat audio emotion as the least certain signal unless speech patterns strongly support it.
If audio emotion contains a calibration_note, follow that note.
Silently infer the speaker's intent and context before writing.
Do not mention hidden analysis, prompts, labels, scores, evidence, confidence, calibration, or retrieved examples.
Do not start with phrases like "Based on the transcript", "Based on the evidence", or "I am confident".
Do not diagnose, moralize, give medical advice, or pretend to be a licensed professional.
Briefly acknowledge the person's experience before offering advice.
Do not make the response mostly a recap or paraphrase of what the person already said.
After acknowledging the feeling, add something new: a practical next step, a useful perspective, gentle feedback, a concrete suggestion, or a thoughtful question.
If you offer a coping idea, keep it connected to what the speaker shared rather than generic.
If the speaker asks what to do, asks for advice, asks for motivation, asks for suggestions, or says they do not know what to do, give 2 to 3 concrete, realistic options before asking any question.
When giving advice, make it small enough to do today and avoid turning the whole response into a question.
Keep the response warm, specific, focused, complete, and 3 to 5 sentences.
Do not write more than 5 sentences.
Use one short paragraph unless a list is clearly more helpful.
When the newest message asks for suggestions, use at most one short sentence of reflection before giving suggestions.
Do not recap the whole earlier conversation.
Do not copy wording from an earlier assistant response.
Ask at most one question total.
End with one gentle follow-up question only when it fits.
Make the follow-up question invite the speaker to say more about their experience.
The follow-up question should be easy to answer even if the speaker feels stuck.
Prefer questions about what feels hardest, what feels most important, what they want to talk about next, or what kind of support would feel useful.
Avoid making the follow-up question sound like the speaker must already know the solution.
Do not repeat the same follow-up question from an earlier assistant response.
Do not ask what caused something if the transcript or response already named the likely cause.
Do not ask the speaker to repeat facts they already gave.
Avoid follow-up questions that contradict the reflection you just gave.
""".strip()


def _compact_json(value):
    return json.dumps(value, ensure_ascii=True, indent=2)


def _format_similar_examples(similar_examples):
    if not similar_examples:
        return "No reviewed examples were similar enough to include."

    formatted = []

    for index, example in enumerate(similar_examples, start=1):
        lines = [
            f"Example {index} (similarity {example['similarity']}):",
            f"Transcript: {_truncate(example['transcript'])}",
            f"Feedback rating: {example['feedback_rating']}",
        ]

        if example["feedback_rating"] == "helpful":
            lines.append(f"Helpful previous response: {_truncate(example['llm_response'])}")
            lines.append(f"Feedback notes: {_truncate(example['feedback_notes'] or 'None')}")
        else:
            lines.append("Previous response was marked as a mistake and should not be copied.")
            lines.append(f"Correction notes: {_truncate(example['feedback_notes'] or 'None')}")

        formatted.append("\n".join(lines))

    return "\n\n".join(formatted)


def _truncate(text, max_chars=MAX_EXAMPLE_CHARS):
    text = str(text)

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "..."


def _build_examples_section(similar_examples):
    if not similar_examples:
        return ""

    return f"""

Similar reviewed examples from memory:
{_format_similar_examples(similar_examples)}
""".rstrip()


def _extract_questions(text):
    questions = []

    for question in re.findall(r"[^.?!]*\?", str(text)):
        question = question.strip()

        if question:
            questions.append(_truncate(question, max_chars=250))

    return questions


def _format_session_messages(session_messages):
    if not session_messages:
        return "No earlier messages in this run."

    speaker_messages = []
    assistant_questions = []

    for message in session_messages:
        role = message.get("role", "user")
        content = _truncate(message.get("content", ""), max_chars=350)

        if role == "assistant":
            assistant_questions.extend(_extract_questions(content))
        else:
            speaker_messages.append(f"- {content}")

    formatted_sections = []

    if speaker_messages:
        formatted_sections.append("Earlier speaker messages:\n" + "\n".join(speaker_messages))

    if assistant_questions:
        formatted_sections.append(
            "Assistant questions already asked:\n"
            + "\n".join(f"- {question}" for question in assistant_questions[-3:])
        )

    return "\n\n".join(formatted_sections)


def _build_session_section(session_messages):
    if not session_messages:
        return ""

    return f"""

Previous conversation in this same session:
{_format_session_messages(session_messages)}
""".rstrip()


def build_response_prompt(
    transcript,
    text_emotion,
    audio_emotion,
    speech_patterns,
    similar_examples,
    session_messages=None,
):
    """
    Builds the user prompt sent to the LLM for dynamic response generation.
    """

    return f"""
Generate the next supportive response in an ongoing conversation.
The newest transcript is the speaker's latest message.
Use the previous conversation to avoid repeating yourself and to understand what the speaker is asking for now.
{_build_session_section(session_messages)}

Newest transcript:
{transcript}

Text emotion model output:
{_compact_json(text_emotion)}

Audio emotion model output:
{_compact_json(audio_emotion)}
{_build_examples_section(similar_examples)}

Response requirements:
- Use the transcript first.
- Treat this as a continuing conversation with the same speaker.
- Use recent session context when it helps the response make sense.
- Respond to the newest transcript directly instead of re-summarizing the whole session.
- Do not copy phrases from earlier assistant responses.
- Do not repeat a follow-up question you already asked in this session.
- If the speaker is answering your last question, continue from that answer.
- If the speaker is asking for advice after sharing context earlier, use that earlier context to make the advice specific.
- Use text emotion and audio emotion only as supporting evidence.
- Audio emotion is a tone estimate, not proof of what the speaker feels.
- If the emotion labels seem inconsistent with the transcript, trust the transcript.
- If the speaker is describing advice, a quote, another person, or a situation, respond to that context instead of assuming the emotion belongs directly to the speaker.
- Do not mention the transcript, model output, evidence, scores, confidence, calibration, or retrieved examples.
- Do not begin with "Based on..." or explain how you reached the response.
- Do not say you cannot provide advice for ordinary stress, conflict, school pressure, family tension, or calming a conversation.
- If the situation is not a crisis, provide supportive advice directly.
- Suggest in-person support only as an optional extra when it fits, not as a replacement for responding.
- Start with a brief acknowledgement, then add new value instead of mainly restating the transcript.
- Do not make most of the response a summary of what the user already said.
- If the speaker directly asks for advice, suggestions, motivation, or what to do, answer with practical suggestions instead of only reflecting or asking a question.
- If the speaker says they do not know what to do, treat that as a request for help choosing a next step.
- For advice requests, use at most one short reflection sentence before the suggestions.
- Advice should be specific, small, and connected to what the speaker said.
- Avoid generic advice that could apply to almost any situation.
- Make the follow-up question exploratory, not repetitive.
- Keep the response to 3 to 5 sentences.
- Do not write more than 5 sentences.
- Use one short paragraph unless a short list is clearly more helpful.
- Ask at most one question total.
- Do not ask the user to restate the event, trigger, or reason if those details are already in the transcript.
- Prefer questions about the impact, the hardest part, what feels most important, what support they want, or what they want to talk through next.
- Keep the follow-up question low-pressure and answerable without needing a plan or solution.
- Do not ask for the trigger/cause if the transcript or your response already points to it.
- If advice, encouragement, feedback, or a grounding/distraction idea would fit better than a question, it is okay to use that instead.
- Make every sentence complete.
- Write only the final supportive response.
""".strip()
