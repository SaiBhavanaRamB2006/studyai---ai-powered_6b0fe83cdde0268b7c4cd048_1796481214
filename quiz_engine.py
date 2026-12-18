import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from groq import Groq

from material_processor import LocalMaterialStore

MODEL_NAME = "openai/gpt-oss-120b"
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
VALID_QUESTION_TYPES = {"mcq", "true_false", "short_answer"}


class LocalQuizResultStore:
    """Local JSON storage for evaluated quiz attempts."""

    def __init__(self, storage_path: str = "data/quiz_results.json") -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.storage_path.exists():
            self._write_all([])

    def _read_all(self) -> List[Dict[str, Any]]:
        try:
            with self.storage_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(f"Failed to read quiz results store: {exc}") from exc

    def _write_all(self, data: List[Dict[str, Any]]) -> None:
        try:
            temp_path = self.storage_path.with_suffix(".tmp")
            with temp_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            temp_path.replace(self.storage_path)
        except OSError as exc:
            raise RuntimeError(f"Failed to write quiz results store: {exc}") from exc

    def save_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        records = self._read_all()
        records.append(result)
        self._write_all(records)
        return result

    def list_results(self, material_id: Optional[str] = None) -> List[Dict[str, Any]]:
        records = self._read_all()
        if material_id is None:
            return records
        return [r for r in records if r.get("material_id") == material_id]


def _get_groq_client(api_key: Optional[str] = None) -> Groq:
    resolved_key = api_key or os.environ.get("GROQ_API_KEY")
    if not resolved_key:
        raise EnvironmentError("GROQ_API_KEY is not set in environment variables.")
    return Groq(api_key=resolved_key)


def _truncate_for_prompt(text: str, max_chars: int = 24_000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[Content truncated for token budget]"


def _normalize_text(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", value.lower())
    return " ".join(cleaned.split())


def generate_quiz(
    material_store: LocalMaterialStore,
    material_id: str,
    *,
    num_questions: int = 9,
    question_types: Optional[List[str]] = None,
    difficulty: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate MCQ, True/False, and Short Answer questions from stored material."""
    material = material_store.get_material(material_id)
    if not material:
        raise KeyError(f"Material not found for ID: {material_id}")

    requested_types = [
        t.strip().lower() for t in (question_types or ["mcq", "true_false", "short_answer"])
        if t.strip().lower() in VALID_QUESTION_TYPES
    ] or ["mcq", "true_false", "short_answer"]

    difficulty_filter = (
        difficulty.strip().lower()
        if difficulty and difficulty.strip().lower() in VALID_DIFFICULTIES
        else None
    )

    client = _get_groq_client(api_key)
    study_text = _truncate_for_prompt(material["content"])
    diff_instruction = (
        f'Set difficulty to "{difficulty_filter}" for questions unless varied slightly, keeping "{difficulty_filter}" primary.'
        if difficulty_filter
        else 'Include a mix of "easy", "medium", and "hard" difficulty ratings.'
    )

    system_prompt = (
        "You are an expert educator creating rigorous assessments grounded strictly in "
        "the provided study material. Respond ONLY with valid JSON."
    )
    user_prompt = f"""
Generate {num_questions} quiz questions from "{material['title']}" using these question types:
{", ".join(requested_types)}.
{diff_instruction}

Formatting rules per question type:
- "mcq": provide 4 distinct options in "options" (e.g. ["A) ...", "B) ...", "C) ...", "D) ..."]), and set "correct_answer" to the exact matching option string.
- "true_false": set "options" to ["True", "False"], and set "correct_answer" to "True" or "False".
- "short_answer": set "options" to [], and set "correct_answer" to a concise, accurate expected answer.

Every question MUST include:
- "question_type": "mcq" | "true_false" | "short_answer"
- "question": string
- "options": list of strings
- "correct_answer": string
- "explanation": clear reason why the answer is correct based on the text
- "topic": specific topic label from the material
- "difficulty": "easy" | "medium" | "hard"

Return JSON in this exact format:
{{
  "questions": [
    {{
      "question_type": "mcq",
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "correct_answer": "...",
      "explanation": "...",
      "topic": "...",
      "difficulty": "medium"
    }}
  ]
}}

Study Material:
\"\"\"
{study_text}
\"\"\"
""".strip()

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.35,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw_json = completion.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model returned invalid JSON for quiz: {exc}") from exc

    raw_questions = parsed.get("questions", [])
    if not isinstance(raw_questions, list) or not raw_questions:
        raise ValueError("No questions were generated by the model.")

    normalized_questions: List[Dict[str, Any]] = []
    for idx, q in enumerate(raw_questions, start=1):
        if not isinstance(q, dict):
            continue
        q_type = str(q.get("question_type", "short_answer")).strip().lower()
        if q_type not in VALID_QUESTION_TYPES:
            q_type = "short_answer"

        question_text = str(q.get("question", "")).strip()
        correct_answer = str(q.get("correct_answer", "")).strip()
        explanation = str(q.get("explanation", "")).strip()
        topic = str(q.get("topic", "General")).strip() or "General"
        q_diff = str(q.get("difficulty", difficulty_filter or "medium")).strip().lower()
        if q_diff not in VALID_DIFFICULTIES:
            q_diff = "medium"

        options = q.get("options", [])
        if not isinstance(options, list):
            options = []
        options = [str(opt).strip() for opt in options if str(opt).strip()]

        if q_type == "true_false" and not options:
            options = ["True", "False"]
        elif q_type == "short_answer":
            options = []

        if question_text and correct_answer:
            normalized_questions.append({
                "question_id": f"q_{idx:03d}",
                "question_type": q_type,
                "question": question_text,
                "options": options,
                "correct_answer": correct_answer,
                "explanation": explanation or "Refer to the study material for details.",
                "topic": topic,
                "difficulty": q_diff,
            })

    if not normalized_questions:
        raise ValueError("Generated quiz questions were missing required fields.")

    return {
        "quiz_id": f"quiz_{uuid.uuid4().hex[:12]}",
        "material_id": material_id,
        "title": f"{material['title']} — Practice Quiz",
        "model": MODEL_NAME,
        "question_count": len(normalized_questions),
        "questions": normalized_questions,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _is_answer_correct(question: Dict[str, Any], user_answer: str) -> bool:
    q_type = question.get("question_type", "short_answer")
    expected = str(question.get("correct_answer", "")).strip()
    given = user_answer.strip()
    if not given:
        return False

    norm_given = _normalize_text(given)
    norm_expected = _normalize_text(expected)

    if q_type == "true_false":
        tf_map = {
            "true": "true",
            "t": "true",
            "yes": "true",
            "1": "true",
            "false": "false",
            "f": "false",
            "no": "false",
            "0": "false",
        }
        return tf_map.get(norm_given, norm_given) == tf_map.get(norm_expected, norm_expected)

    if q_type == "mcq":
        if norm_given == norm_expected:
            return True
        # Allow single-letter choice like "A" or "a" matching option prefix "A)" or "A."
        if len(norm_given) == 1 and norm_given.isalpha():
            for opt in question.get("options", []):
                opt_str = str(opt).strip()
                if re.match(rf"^{re.escape(norm_given)}[\)\.\:\-\s]", opt_str.lower()):
                    return _normalize_text(opt_str) == norm_expected
        return False

    # Short answer: exact normalized match or strong token overlap against key terms
    if norm_given == norm_expected:
        return True
    expected_tokens = {tok for tok in norm_expected.split() if len(tok) > 2}
    given_tokens = {tok for tok in norm_given.split() if len(tok) > 2}
    if not expected_tokens:
        return False
    overlap_ratio = len(expected_tokens & given_tokens) / len(expected_tokens)
    return overlap_ratio >= 0.75


def evaluate_and_store_quiz(
    quiz: Dict[str, Any],
    user_answers: Dict[str, str],
    result_store: LocalQuizResultStore,
) -> Dict[str, Any]:
    """Evaluate submitted answers by question_id, compute score, and save result."""
    questions = quiz.get("questions", [])
    if not questions:
        raise ValueError("Quiz contains no questions to evaluate.")

    detailed_results: List[Dict[str, Any]] = []
    missed_topics_set: List[str] = []
    correct_count = 0

    for q in questions:
        qid = q["question_id"]
        submitted = str(user_answers.get(qid, "")).strip()
        is_correct = _is_answer_correct(q, submitted)
        if is_correct:
            correct_count += 1
        else:
            topic = q.get("topic", "General")
            if topic not in missed_topics_set:
                missed_topics_set.append(topic)

        detailed_results.append({
            "question_id": qid,
            "question_type": q.get("question_type"),
            "topic": q.get("topic", "General"),
            "difficulty": q.get("difficulty", "medium"),
            "question": q.get("question"),
            "user_answer": submitted,
            "correct_answer": q.get("correct_answer"),
            "is_correct": is_correct,
            "explanation": q.get("explanation"),
        })

    total = len(questions)
    percentage = round((correct_count / total) * 100, 2)

    attempt_record = {
        "attempt_id": f"attempt_{uuid.uuid4().hex[:12]}",
        "quiz_id": quiz.get("quiz_id", "unknown_quiz"),
        "material_id": quiz.get("material_id", "unknown_material"),
        "score": correct_count,
        "total_questions": total,
        "percentage": percentage,
        "incorrect_topics": missed_topics_set,
        "results": detailed_results,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }
    return result_store.save_result(attempt_record)