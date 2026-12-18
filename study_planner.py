import json
import os
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from groq import Groq

from material_processor import LocalMaterialStore
from quiz_engine import LocalQuizResultStore

MODEL_NAME = "openai/gpt-oss-120b"
VALID_PRIORITIES = {"high", "medium", "low"}
VALID_ACTIVITIES = {"reading", "flashcards", "quiz", "practice", "review"}


class LocalProgressStore:
    """Local JSON storage for learning progress, completed tasks, and schedules."""

    def __init__(self, storage_path: str = "data/progress.json") -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.storage_path.exists():
            self._write_all({
                "completed_tasks": [],
                "schedules": [],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })

    def _read_all(self) -> Dict[str, Any]:
        try:
            with self.storage_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    return {"completed_tasks": [], "schedules": []}
                data.setdefault("completed_tasks", [])
                data.setdefault("schedules", [])
                return data
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(f"Failed to read progress store: {exc}") from exc

    def _write_all(self, data: Dict[str, Any]) -> None:
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        try:
            temp_path = self.storage_path.with_suffix(".tmp")
            with temp_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            temp_path.replace(self.storage_path)
        except OSError as exc:
            raise RuntimeError(f"Failed to write progress store: {exc}") from exc

    def mark_task_completed(self, task_id: str, title: Optional[str] = None) -> Dict[str, Any]:
        data = self._read_all()
        existing_ids = {item.get("task_id") for item in data["completed_tasks"]}
        if task_id not in existing_ids:
            data["completed_tasks"].append({
                "task_id": task_id,
                "title": title or task_id,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            })
            self._write_all(data)
        return data

    def save_schedule(self, schedule: Dict[str, Any]) -> Dict[str, Any]:
        data = self._read_all()
        data["schedules"].append(schedule)
        self._write_all(data)
        return schedule

    def get_state(self) -> Dict[str, Any]:
        return self._read_all()


def _get_groq_client(api_key: Optional[str] = None) -> Groq:
    resolved_key = api_key or os.environ.get("GROQ_API_KEY")
    if not resolved_key:
        raise EnvironmentError("GROQ_API_KEY is not set in environment variables.")
    return Groq(api_key=resolved_key)


def _truncate_for_prompt(text: str, max_chars: int = 16_000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[Content truncated for token budget]"


def get_learning_progress(
    quiz_store: LocalQuizResultStore,
    progress_store: LocalProgressStore,
    *,
    material_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute student learning statistics, quiz history, averages, weak topics, and completed tasks."""
    attempts = quiz_store.list_results(material_id=material_id)
    state = progress_store.get_state()
    completed_tasks = state.get("completed_tasks", [])

    quiz_history: List[Dict[str, Any]] = []
    topic_miss_counts: Dict[str, int] = {}
    total_pct = 0.0

    for att in attempts:
        pct = float(att.get("percentage", 0.0))
        total_pct += pct
        quiz_history.append({
            "attempt_id": att.get("attempt_id"),
            "quiz_id": att.get("quiz_id"),
            "material_id": att.get("material_id"),
            "score": att.get("score"),
            "total_questions": att.get("total_questions"),
            "percentage": pct,
            "incorrect_topics": att.get("incorrect_topics", []),
            "submitted_at": att.get("submitted_at"),
        })
        for topic in att.get("incorrect_topics", []):
            topic_miss_counts[topic] = topic_miss_counts.get(topic, 0) + 1

    attempts_count = len(attempts)
    average_score = round(total_pct / attempts_count, 2) if attempts_count > 0 else 0.0
    weak_topics = [
        topic for topic, _ in sorted(topic_miss_counts.items(), key=lambda x: x[1], reverse=True)
    ]

    return {
        "material_filter": material_id,
        "statistics": {
            "total_quizzes_taken": attempts_count,
            "average_score_percentage": average_score,
            "completed_tasks_count": len(completed_tasks),
            "weak_topics_count": len(weak_topics),
        },
        "average_score": average_score,
        "weak_topics": weak_topics,
        "quiz_history": quiz_history,
        "completed_tasks": completed_tasks,
    }


def generate_seven_day_schedule(
    material_store: LocalMaterialStore,
    quiz_store: LocalQuizResultStore,
    progress_store: LocalProgressStore,
    material_id: str,
    *,
    exam_date: Optional[str] = None,
    daily_minutes: int = 60,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a personalized 7-day study plan using material, weak topics, and optional exam date."""
    material = material_store.get_material(material_id)
    if not material:
        raise KeyError(f"Material not found for ID: {material_id}")

    progress = get_learning_progress(quiz_store, progress_store, material_id=material_id)
    weak_topics = progress["weak_topics"]

    days_until_exam: Optional[int] = None
    parsed_exam_date: Optional[str] = None
    if exam_date:
        try:
            target = date.fromisoformat(exam_date.strip())
            parsed_exam_date = target.isoformat()
            days_until_exam = (target - date.today()).days
        except ValueError as exc:
            raise ValueError("exam_date must be in YYYY-MM-DD format.") from exc

    client = _get_groq_client(api_key)
    study_excerpt = _truncate_for_prompt(material["content"])

    system_prompt = (
        "You are an adaptive study coach creating realistic, structured 7-day study schedules "
        "grounded in the student's uploaded notes and weak topics. Respond ONLY with valid JSON."
    )
    user_prompt = f"""
Create a 7-day study schedule for "{material['title']}" (Day 1 through Day 7).
- Daily target study time: ~{daily_minutes} minutes/day
- Weak topics to prioritize early and revisit: {weak_topics if weak_topics else ["None identified yet; cover all core topics evenly"]}
- Optional exam date: {parsed_exam_date or "Not specified"} (days from today: {days_until_exam if days_until_exam is not None else "N/A"})

Each of the 7 days MUST include:
- "day": integer 1 to 7
- "daily_goal": concise objective for the day
- "focus_topics": list of 1-3 topic strings
- "tasks": list of task objects, each with:
  - "task_id": string (e.g. "d1_t1")
  - "title": actionable study task
  - "time_slot": e.g. "09:00 - 09:45" or "45 mins"
  - "priority": "high" | "medium" | "low"
  - "activity_type": "reading" | "flashcards" | "quiz" | "practice" | "review"
- "study_tip": practical study tip for that day

Return JSON in this exact structure:
{{
  "schedule_title": "...",
  "days": [
    {{
      "day": 1,
      "daily_goal": "...",
      "focus_topics": ["..."],
      "tasks": [
        {{
          "task_id": "d1_t1",
          "title": "...",
          "time_slot": "...",
          "priority": "high",
          "activity_type": "reading"
        }}
      ],
      "study_tip": "..."
    }}
  ]
}}

Study Material Excerpt:
\"\"\"
{study_excerpt}
\"\"\"
""".strip()

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.4,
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
        raise ValueError(f"Model returned invalid JSON for 7-day schedule: {exc}") from exc

    raw_days = parsed.get("days", [])
    if not isinstance(raw_days, list) or not raw_days:
        raise ValueError("Model returned no daily schedule items.")

    normalized_days: List[Dict[str, Any]] = []
    for idx, d in enumerate(raw_days[:7], start=1):
        if not isinstance(d, dict):
            continue
        focus_topics = d.get("focus_topics", [])
        if not isinstance(focus_topics, list):
            focus_topics = [str(focus_topics)] if focus_topics else ["General Review"]
        focus_topics = [str(t).strip() for t in focus_topics if str(t).strip()] or ["General Review"]

        raw_tasks = d.get("tasks", [])
        if not isinstance(raw_tasks, list):
            raw_tasks = []

        tasks: List[Dict[str, str]] = []
        for t_idx, task in enumerate(raw_tasks, start=1):
            if not isinstance(task, dict):
                continue
            priority = str(task.get("priority", "medium")).strip().lower()
            if priority not in VALID_PRIORITIES:
                priority = "medium"
            activity = str(task.get("activity_type", "review")).strip().lower()
            if activity not in VALID_ACTIVITIES:
                activity = "review"
            title = str(task.get("title", "")).strip()
            if title:
                tasks.append({
                    "task_id": str(task.get("task_id") or f"d{idx}_t{t_idx}").strip(),
                    "title": title,
                    "time_slot": str(task.get("time_slot", "30 mins")).strip() or "30 mins",
                    "priority": priority,
                    "activity_type": activity,
                })

        normalized_days.append({
            "day": int(d.get("day") or idx),
            "daily_goal": str(d.get("daily_goal", f"Day {idx} study session")).strip(),
            "focus_topics": focus_topics,
            "tasks": tasks,
            "study_tip": str(d.get("study_tip", "Review active recall questions before moving on.")).strip(),
        })

    schedule_record = {
        "schedule_id": f"sched_{uuid.uuid4().hex[:12]}",
        "material_id": material_id,
        "schedule_title": str(parsed.get("schedule_title") or f"7-Day Plan: {material['title']}").strip(),
        "exam_date": parsed_exam_date,
        "days_until_exam": days_until_exam,
        "prioritized_weak_topics": weak_topics,
        "days": normalized_days,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    return progress_store.save_schedule(schedule_record)