import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from groq import Groq

from material_processor import LocalMaterialStore

MODEL_NAME = "openai/gpt-oss-120b"
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


class LocalFlashcardStore:
    """Local JSON storage for generated flashcard sets."""

    def __init__(self, storage_path: str = "data/flashcards.json") -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.storage_path.exists():
            self._write_all({})

    def _read_all(self) -> Dict[str, Dict[str, Any]]:
        try:
            with self.storage_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(f"Failed to read flashcard store: {exc}") from exc

    def _write_all(self, data: Dict[str, Dict[str, Any]]) -> None:
        try:
            temp_path = self.storage_path.with_suffix(".tmp")
            with temp_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            temp_path.replace(self.storage_path)
        except OSError as exc:
            raise RuntimeError(f"Failed to write flashcard store: {exc}") from exc

    def save_deck(self, deck: Dict[str, Any]) -> Dict[str, Any]:
        data = self._read_all()
        data[deck["deck_id"]] = deck
        self._write_all(data)
        return deck

    def get_deck(self, deck_id: str) -> Optional[Dict[str, Any]]:
        return self._read_all().get(deck_id)

    def get_decks_by_material(self, material_id: str) -> List[Dict[str, Any]]:
        return [
            deck for deck in self._read_all().values()
            if deck.get("material_id") == material_id
        ]


def _get_groq_client(api_key: Optional[str] = None) -> Groq:
    resolved_key = api_key or os.environ.get("GROQ_API_KEY")
    if not resolved_key:
        raise EnvironmentError("GROQ_API_KEY is not set in environment variables.")
    return Groq(api_key=resolved_key)


def _truncate_for_prompt(text: str, max_chars: int = 24_000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[Content truncated for token budget]"


def generate_markdown_summary(
    material_store: LocalMaterialStore,
    material_id: str,
    *,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Retrieve material by ID and generate a structured Markdown study summary."""
    material = material_store.get_material(material_id)
    if not material:
        raise KeyError(f"Material not found for ID: {material_id}")

    client = _get_groq_client(api_key)
    study_text = _truncate_for_prompt(material["content"])

    system_prompt = (
        "You are an expert academic tutor. Create clear, accurate, well-structured study notes "
        "strictly grounded in the provided study material. Do not invent facts outside the text."
    )
    user_prompt = f"""
Analyze the study material titled "{material['title']}" and produce a comprehensive Markdown summary
using these exact top-level sections:

# {material['title']} — Study Summary

## Topic Overviews
Provide a concise overview of each main topic covered.

## Key Concepts
List and explain the most important ideas and relationships.

## Definitions
Define key terms clearly in bullet points (`**Term**: Definition`).

## Core Principles
Highlight foundational rules, laws, mechanisms, or frameworks.

## Revision Notes
Give high-yield exam takeaways, common pitfalls, and quick review points.

Study Material:
\"\"\"
{study_text}
\"\"\"
""".strip()

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.3,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    summary_md = (completion.choices[0].message.content or "").strip()
    return {
        "material_id": material_id,
        "title": material["title"],
        "model": MODEL_NAME,
        "summary_markdown": summary_md,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def generate_and_store_flashcards(
    material_store: LocalMaterialStore,
    flashcard_store: LocalFlashcardStore,
    material_id: str,
    *,
    num_cards: int = 12,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate leveled Q&A flashcards with topic labels and save to local JSON storage."""
    material = material_store.get_material(material_id)
    if not material:
        raise KeyError(f"Material not found for ID: {material_id}")

    client = _get_groq_client(api_key)
    study_text = _truncate_for_prompt(material["content"])

    system_prompt = (
        "You are an academic assessment designer. Generate high-quality study flashcards "
        "grounded strictly in the provided text. Respond ONLY with valid JSON."
    )
    user_prompt = f"""
Create {num_cards} study flashcards from "{material['title']}".
Include a balanced mix of "easy", "medium", and "hard" difficulty levels.

Return a JSON object with this exact structure:
{{
  "flashcards": [
    {{
      "question": "Clear question or prompt",
      "answer": "Accurate, concise answer",
      "topic": "Specific topic name from the material",
      "difficulty": "easy | medium | hard"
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
        raise ValueError(f"Model returned invalid JSON for flashcards: {exc}") from exc

    raw_cards = parsed.get("flashcards", [])
    if not isinstance(raw_cards, list) or not raw_cards:
        raise ValueError("No flashcards were returned by the model.")

    normalized_cards: List[Dict[str, str]] = []
    for idx, card in enumerate(raw_cards, start=1):
        if not isinstance(card, dict):
            continue
        question = str(card.get("question", "")).strip()
        answer = str(card.get("answer", "")).strip()
        topic = str(card.get("topic", "General")).strip() or "General"
        difficulty = str(card.get("difficulty", "medium")).strip().lower()
        if difficulty not in VALID_DIFFICULTIES:
            difficulty = "medium"
        if question and answer:
            normalized_cards.append({
                "card_id": f"card_{idx:03d}",
                "question": question,
                "answer": answer,
                "topic": topic,
                "difficulty": difficulty,
            })

    if not normalized_cards:
        raise ValueError("Flashcard items were missing valid question/answer fields.")

    deck = {
        "deck_id": f"deck_{uuid.uuid4().hex[:12]}",
        "material_id": material_id,
        "title": f"{material['title']} — Flashcards",
        "model": MODEL_NAME,
        "card_count": len(normalized_cards),
        "cards": normalized_cards,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    return flashcard_store.save_deck(deck)