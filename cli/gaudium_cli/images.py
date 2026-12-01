"""Read local image attachments and recognize terminal path drops."""
import base64
import io
from dataclasses import dataclass
from pathlib import Path
import shlex
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageOps


MIME = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "GIF": "image/gif"}
SUFFIXES = {".jpeg", ".jpg", ".png", ".webp", ".gif"}
MAX_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True)
class Attachment:
    name: str
    preview: bytes
    url: str


def load_image(path: Path) -> Attachment:
    if not path.is_file():
        raise ValueError(f"Image file does not exist: {path}")
    with path.open("rb") as source:
        data = source.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"{path.name} exceeds the 20 MiB attachment limit")
    try:
        with Image.open(io.BytesIO(data), formats=list(MIME)) as img:
            mime = MIME[img.format]
            if img.width * img.height > 40_000_000:
                raise ValueError(f"{path.name} exceeds the 40 megapixel preview limit")
            img.thumbnail((240, 144))
            thumb = ImageOps.exif_transpose(img).convert("RGBA")
            thumb.thumbnail((240, 144))
            out = io.BytesIO()
            thumb.save(out, format="PNG")
    except (OSError, SyntaxError, Image.DecompressionBombError) as err:
        raise ValueError(f"Could not read {path.name} as PNG, JPEG, WebP or GIF") from err
    encoded = base64.b64encode(data).decode("ascii")
    return Attachment(path.name, out.getvalue(), f"data:{mime};base64,{encoded}")


def local_path(value: str) -> Path:
    if value.startswith("file:"):
        uri = urlsplit(value)
        if uri.netloc.lower() not in ("", "localhost") or uri.query or uri.fragment:
            raise ValueError("Only local file URIs can be attached")
        value = unquote(uri.path)
    return Path(value).expanduser()


def drop_paths(text: str) -> list[Path]:
    """Recognize an entire paste consisting of existing image paths."""
    raw = text.strip()
    if not raw or len(raw) > 32768:
        return []
    try:
        # File managers differ on quoting a single path with spaces.
        def candidates():
            yield [raw]
            yield shlex.split(raw)

        for parts in candidates():
            paths = [local_path(part) for part in parts]
            if paths and all(p.suffix.lower() in SUFFIXES and p.is_file() for p in paths):
                return paths
    except (OSError, RuntimeError, ValueError):
        pass
    return []


def user_message(text: str, attachments: list[Attachment]) -> dict:
    if not attachments:
        return {"role": "user", "content": text}
    parts = [{"type": "image_url", "image_url": {"url": a.url}} for a in attachments]
    if text:
        parts.append({"type": "text", "text": text})
    return {"role": "user", "content": parts}
