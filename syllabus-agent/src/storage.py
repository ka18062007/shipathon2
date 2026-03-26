import json
import os
from pathlib import Path

STORAGE_DIR = Path("/app/data/syllabi")
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

def save_syllabus(course_id: str, content: str, metadata: dict) -> dict:
    record = {
        "course_id": course_id,
        "content": content,
        "metadata": metadata
    }
    path = STORAGE_DIR / f"{course_id}.json"
    with open(path, "w") as f:
        json.dump(record, f)
    return record

def load_syllabus(course_id: str) -> dict | None:
    path = STORAGE_DIR / f"{course_id}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)

def list_syllabi() -> list[str]:
    return [p.stem for p in STORAGE_DIR.glob("*.json")]