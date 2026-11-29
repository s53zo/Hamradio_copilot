"""Publish generated files without exposing a partially written snapshot."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        try:
            temp.write(content)
            temp.flush()
            os.fchmod(temp.fileno(), 0o644)
            temp.close()
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)
