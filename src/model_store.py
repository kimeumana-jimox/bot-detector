"""Save and load the trained model bundle safely.

joblib files are Python pickles: loading one can run any code inside it.
So a model is only ever loaded if
  1. it sits inside this project's models/ folder (no loading from an
     uploaded or arbitrary path), and
  2. its SHA-256 matches the .sha256 file written when it was trained
     (a swapped or tampered file is refused).
This does not make a pickle safe against someone who can write BOTH files;
it stops accidental and casual tampering, and it means the dashboard never
loads a model from user input (D34).
"""

import hashlib
from pathlib import Path

import joblib

from src import config


class ModelIntegrityError(RuntimeError):
    """The model file is missing, outside models/, or does not match its hash."""


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_bundle(bundle, path=config.MODEL_FILE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    hash_path = path.with_name(path.name + ".sha256")
    hash_path.write_text(_sha256(path) + "\n", encoding="ascii")
    return path, hash_path


def load_bundle(path=config.MODEL_FILE, models_dir=config.MODELS_DIR):
    path = Path(path).resolve()
    if not path.is_relative_to(Path(models_dir).resolve()):
        raise ModelIntegrityError("Models are only loaded from the project's models/ folder.")
    hash_path = path.with_name(path.name + ".sha256")
    if not path.is_file() or not hash_path.is_file():
        raise ModelIntegrityError("No trained model found. Run: python -m src.train_model")
    expected = hash_path.read_text(encoding="ascii").strip()
    if _sha256(path) != expected:
        raise ModelIntegrityError("Model file does not match its recorded SHA-256; refusing to load it.")
    return joblib.load(path)
