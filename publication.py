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


ASSETS = {
    "tooltip_js": "assets/popper.min.js",
    "tooltip_library": "assets/tippy-bundle.umd.min.js",
    "tooltip_css": "assets/tippy-scale.css",
}


def write_if_changed(path, content):
    try:
        if path.read_bytes() == content:
            return
    except FileNotFoundError:
        pass
    atomic_write(path, content)


def ensure_assets(output_folder):
    vendor = Path(__file__).with_name("vendor")
    for key in ASSETS.values():
        write_if_changed(Path(output_folder) / key, (vendor / Path(key).name).read_bytes())
    return ASSETS


def upload_html(path, bucket):
    import boto3
    boto3.client("s3").upload_file(str(path), bucket, path.name,
                                   ExtraArgs={"ContentType": "text/html; charset=utf-8"})
