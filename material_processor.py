import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import docx
from PyPDF2 import PdfReader


class MaterialValidationError(ValueError):
    """Raised when uploaded file or pasted text fails validation."""


class LocalMaterialStore:
    """Local JSON storage for uploaded study materials."""

    def __init__(self, storage_path: str = "data/materials.json") -> None:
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
            raise RuntimeError(f"Failed to read material store: {exc}") from exc

    def _write_all(self, data: Dict[str, Dict[str, Any]]) -> None:
        try:
            temp_path = self.storage_path.with_suffix(".tmp")
            with temp_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            temp_path.replace(self.storage_path)
        except OSError as exc:
            raise RuntimeError(f"Failed to write material store: {exc}") from exc

    def save_material(self, record: Dict[str, Any]) -> Dict[str, Any]:
        data = self._read_all()
        data[record["material_id"]] = record
        self._write_all(data)
        return record

    def get_material(self, material_id: str) -> Optional[Dict[str, Any]]:
        return self._read_all().get(material_id)

    def list_materials(self) -> Dict[str, Dict[str, Any]]:
        return self._read_all()


ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MIN_TEXT_CHARS = 20
MAX_TEXT_CHARS = 200_000


def extract_pdf_text(file_path: Path) -> str:
    try:
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    except Exception as exc:
        raise RuntimeError(f"Error extracting text from PDF '{file_path.name}': {exc}") from exc


def extract_docx_text(file_path: Path) -> str:
    try:
        document = docx.Document(str(file_path))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
       
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        return "\n\n".join(paragraphs)
    except Exception as exc:
        raise RuntimeError(f"Error extracting text from DOCX '{file_path.name}': {exc}") from exc


def extract_txt_text(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return file_path.read_text(encoding="latin-1")
    except OSError as exc:
        raise RuntimeError(f"Error reading TXT file '{file_path.name}': {exc}") from exc


def validate_and_clean_text(text: str) -> str:
    cleaned = "\n".join(line.strip() for line in text.replace("\r\n", "\n").splitlines())
    cleaned = "\n\n".join(block for block in cleaned.split("\n\n") if block.strip()).strip()
    if len(cleaned) < MIN_TEXT_CHARS:
        raise MaterialValidationError(
            f"Text is too short ({len(cleaned)} chars). Minimum is {MIN_TEXT_CHARS} characters."
        )
    if len(cleaned) > MAX_TEXT_CHARS:
        raise MaterialValidationError(
            f"Text is too long ({len(cleaned)} chars). Maximum is {MAX_TEXT_CHARS} characters."
        )
    return cleaned


def process_and_store_material(
    store: LocalMaterialStore,
    *,
    file_path: Optional[str] = None,
    raw_text: Optional[str] = None,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate input, extract text, compute word count, and save to local JSON storage."""
    if file_path:
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise MaterialValidationError(f"File does not exist: {file_path}")
        ext = path.suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise MaterialValidationError(
                f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            )
        if ext == ".pdf":
            extracted = extract_pdf_text(path)
        elif ext == ".docx":
            extracted = extract_docx_text(path)
        else:
            extracted = extract_txt_text(path)

        source_type = ext.lstrip(".")
        source_name = path.name
        resolved_title = title.strip() if title and title.strip() else path.stem
    elif raw_text is not None:
        extracted = raw_text
        source_type = "text"
        source_name = "direct_input"
        resolved_title = title.strip() if title and title.strip() else "Pasted Study Notes"
    else:
        raise MaterialValidationError("Provide either 'file_path' (.pdf, .docx, .txt) or 'raw_text'.")

    cleaned_text = validate_and_clean_text(extracted)
    word_count = len(cleaned_text.split())
    material_id = f"mat_{uuid.uuid4().hex[:12]}"

    record = {
        "material_id": material_id,
        "title": resolved_title,
        "source_type": source_type,
        "source_name": source_name,
        "word_count": word_count,
        "char_count": len(cleaned_text),
        "content": cleaned_text,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    return store.save_material(record)