"""Additional performance art commissioned against a previously approved neutral drawing."""

import hashlib
import json

from .models.schemas import ArmGestureSpec, CharacterSpec


def _fingerprint(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def performance_design(root, design):
    path = root / "performance_request.json"
    if not path.is_file():
        return design
    data = json.loads(path.read_bytes())
    if data.get("art_sha256") != _fingerprint(root / "input.png"):
        raise ValueError("追加姿势对应的中性原画已改变，请重新确认设计")
    gestures = {g.id: g for g in design.arm_gestures}
    for record in data.get("arm_gestures", []):
        gesture = ArmGestureSpec.model_validate(record)
        gestures[gesture.id] = gesture
    return CharacterSpec.model_validate(
        {**design.model_dump(), "arm_gestures": list(gestures.values())}
    )
