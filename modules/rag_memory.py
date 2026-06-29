import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime

from modules.settings import RAG_DATABASE_PATH, RAG_K_NEIGHBORS


TOKEN_PATTERN = re.compile(r"[a-z0-9']+")


def _tokenize(text):
    return TOKEN_PATTERN.findall(text.lower())


def _vectorize(text):
    return Counter(_tokenize(text))


def _cosine_similarity(left_text, right_text):
    left = _vectorize(left_text)
    right = _vectorize(right_text)

    if not left or not right:
        return 0.0

    shared_tokens = set(left) & set(right)
    dot_product = sum(left[token] * right[token] for token in shared_tokens)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))

    if left_norm == 0 or right_norm == 0:
        return 0.0

    return dot_product / (left_norm * right_norm)


def _json_dumps(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def _json_loads(value):
    if not value:
        return None

    return json.loads(value)


def _emotion_search_text(emotion_result):
    scores = emotion_result.get("top_scores", emotion_result)

    return " ".join(
        f"{item.get('label', '')} {item.get('score', '')}"
        for item in scores
        if isinstance(item, dict)
    )


class ResponseMemory:
    """
    Stores reviewed interactions and retrieves similar ones for RAG.
    """

    def __init__(self, database_path=RAG_DATABASE_PATH):
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    def _connect(self):
        return sqlite3.connect(self.database_path)

    def _initialize_database(self):
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS response_examples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    transcript TEXT NOT NULL,
                    text_emotion_json TEXT NOT NULL,
                    audio_emotion_json TEXT NOT NULL,
                    speech_patterns_json TEXT NOT NULL,
                    similar_examples_json TEXT NOT NULL,
                    llm_prompt TEXT NOT NULL,
                    llm_response TEXT NOT NULL,
                    feedback_rating TEXT NOT NULL,
                    feedback_notes TEXT NOT NULL
                )
                """
            )

    def retrieve_similar_examples(self, transcript, text_emotion, audio_emotion, limit=RAG_K_NEIGHBORS):
        query_text = " ".join(
            [
                transcript,
                _emotion_search_text(text_emotion),
                _emotion_search_text({"top_scores": audio_emotion}),
            ]
        )

        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT *
                FROM response_examples
                WHERE feedback_rating != 'skipped'
                   OR TRIM(feedback_notes) != ''
                """
            ).fetchall()

        scored_rows = []

        for row in rows:
            row_text = " ".join(
                [
                    row["transcript"],
                    row["llm_response"],
                    row["feedback_rating"],
                    row["feedback_notes"],
                ]
            )
            similarity = _cosine_similarity(query_text, row_text)

            if similarity > 0:
                scored_rows.append((similarity, row))

        scored_rows.sort(key=lambda item: item[0], reverse=True)

        return [
            {
                "id": row["id"],
                "similarity": round(float(similarity), 3),
                "transcript": row["transcript"],
                "llm_response": row["llm_response"],
                "feedback_rating": row["feedback_rating"],
                "feedback_notes": row["feedback_notes"],
                "text_emotion": _json_loads(row["text_emotion_json"]),
                "audio_emotion": _json_loads(row["audio_emotion_json"]),
            }
            for similarity, row in scored_rows[:limit]
        ]

    def save_interaction(
        self,
        transcript,
        text_emotion,
        audio_emotion,
        speech_patterns,
        similar_examples,
        llm_prompt,
        llm_response,
        feedback_rating,
        feedback_notes,
    ):
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO response_examples (
                    created_at,
                    transcript,
                    text_emotion_json,
                    audio_emotion_json,
                    speech_patterns_json,
                    similar_examples_json,
                    llm_prompt,
                    llm_response,
                    feedback_rating,
                    feedback_notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    transcript,
                    _json_dumps(text_emotion),
                    _json_dumps(audio_emotion),
                    _json_dumps(speech_patterns),
                    _json_dumps(similar_examples),
                    llm_prompt,
                    llm_response,
                    feedback_rating,
                    feedback_notes,
                ),
            )
