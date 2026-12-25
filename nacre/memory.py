"""One private preference store for every model on this account."""

import json
import os
import tempfile
from pathlib import Path

from nacre.planning import DEFAULT_PROFILE, DEFAULT_TPS, PROFILES

ANSWER_KEYS = ("language", "style", "coding", "detail", "format", "testing",
               "packages", "examples", "terminology")
NUMBER_KEYS = ("ram-gib", "vram-gib", "target-tps")
KEYS = ("profile", *NUMBER_KEYS, *ANSWER_KEYS)
FEEDBACK = ("desktop-lag", "slow-generation", "too-verbose", "too-brief")


def location() -> Path:
    root = Path(os.environ.get("XDG_STATE_HOME", ""))
    if not root.is_absolute():
        root = Path.home() / ".local/state"
    return root / "nacre/preferences.json"


def _validate(key, value):
    if key not in KEYS:
        raise ValueError(f"choose a preference from {', '.join(KEYS)}")
    if not isinstance(value, str) or not value.strip() or len(value) > 500 or not value.isprintable():
        raise ValueError("use 1 to 500 printable characters per preference")
    if key == "profile" and value not in PROFILES:
        raise ValueError(f"choose a profile from {', '.join(PROFILES)}")
    if key in NUMBER_KEYS and not (value.isascii() and value.isdecimal() and int(value) > 0):
        raise ValueError(f"{key} requires a positive integer")


def read() -> dict[str, str]:
    path = location()
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        prefs = json.loads(raw)
        if not isinstance(prefs, dict):
            raise ValueError
        for key, value in prefs.items():
            _validate(key, value)
    except ValueError as exc:
        raise ValueError(f"Invalid preferences in {path}. Check the file or use --no-memory.") from exc
    return prefs


def _feedback(prefs, issue):
    if issue == "desktop-lag":
        names = list(PROFILES)
        current = names.index(prefs.get("profile", DEFAULT_PROFILE))
        return "profile", names[max(0, current - 1)]
    if issue == "slow-generation":
        goal = int(prefs.get("target-tps", DEFAULT_TPS))
        return "target-tps", str(max(goal, 30 if goal < 30 else 50))
    if issue == "too-verbose":
        return "detail", "Lead with the answer and keep explanations short."
    if issue == "too-brief":
        return "detail", "Explain the steps and include a concrete example when helpful."
    raise ValueError(f"choose feedback from {', '.join(FEEDBACK)}")


def change(action: str, key: str = "", value: str = "", *, learned=None) -> str:
    """Serialize concurrent chat edits and atomically replace a private JSON file."""
    import fcntl

    path = location()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if action == "clear":
            path.unlink(missing_ok=True)
            return "Cleared saved preferences."
        prefs = read()
        if action == "learn":
            edits = {k: v for k, v in learned.items() if prefs.get(k) != v}
            if not edits:
                return ""
            for name, note in edits.items():
                if name not in ANSWER_KEYS:
                    raise ValueError("Chat can only update answer preferences.")
                _validate(name, note)
            prefs.update(edits)
            message = "Remembered " + ", ".join(edits) + " across models."
        elif action == "forget":
            if key not in prefs:
                raise ValueError(f"No saved preference for {key}")
            del prefs[key]
            message = f"Forgot {key}."
        elif action in ("set", "feedback"):
            if action == "feedback":
                key, value = _feedback(prefs, key)
            value = value.strip()
            _validate(key, value)
            prefs[key] = value
            message = f"Saved {key} = {value}"
        else:
            raise ValueError("unknown memory operation")
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                         delete_on_close=False) as tmp:
            json.dump(prefs, tmp, indent=2, ensure_ascii=False, sort_keys=True)
            tmp.write("\n")
            tmp.close()
            os.replace(tmp.name, path)
        return message
    finally:
        os.close(lock)


def describe() -> str:
    prefs = read()
    return "\n".join(f"{key} = {value}" for key, value in prefs.items()) or "No saved preferences."


def personalize(prompt: str, prefs: dict[str, str]) -> str:
    notes = [f"{key} = {prefs[key]}" for key in ANSWER_KEYS if key in prefs]
    if not notes:
        return prompt
    return ("My saved preferences apply unless my current request says otherwise.\n"
            + "\n".join(notes) + "\n\nMy current request follows.\n" + prompt)
