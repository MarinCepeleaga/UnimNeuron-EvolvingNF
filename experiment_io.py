"""Read, write, and hash experiment artifacts."""

import hashlib
import json


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_save(path, document):
    temp = path.with_suffix(".tmp")
    save(temp, document)
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
