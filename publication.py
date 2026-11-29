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


class S3Publisher:
    def __init__(self, bucket, client=None):
        if client is None:
            import boto3
            client = boto3.client("s3")
        self.bucket = bucket
        self.client = client
        self.published = {}

    def publish(self, folder, html_name, data_name=None):
        # Publish dependencies before the shell that refers to them.
        objects = list(ASSETS.values())
        if data_name:
            objects.append(data_name)
        objects.append(html_name)
        for key in objects:
            path = Path(folder) / key
            content = path.read_bytes()
            if key != data_name and self.published.get(key) == content:
                continue
            content_type = {".html": "text/html; charset=utf-8", ".css": "text/css",
                            ".js": "application/javascript", ".json": "application/json"}[path.suffix]
            self.client.put_object(Bucket=self.bucket, Key=key, Body=content,
                                   ContentType=content_type, CacheControl="no-cache")
            if key != data_name:
                self.published[key] = content
