from __future__ import annotations

import hashlib
import json
import mimetypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_DEFAULT_MIME = "application/octet-stream"


def attachment_digest(path: Path) -> dict[str, Any]:
    """Summarize an attachment without embedding its bytes."""
    p = Path(path)
    try:
        data = p.read_bytes()
        digest = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    except OSError as exc:
        digest = {"error": str(exc)}
    return {
        "filename": p.name,
        "path": str(p),
        "mime": mimetypes.guess_type(p.name)[0] or _DEFAULT_MIME,
        **digest,
    }


def dump_response(response: Any) -> Any:
    """Best-effort serialization of a LiteLLM response object."""
    if response is None:
        return None
    for attr in ("model_dump", "dict"):
        fn = getattr(response, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:  # noqa: BLE001 - fall through to str()
                pass
    return str(response)


def _safe(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.#") else "_" for c in name)


def write(output_dir: Path, kind: str, key: str, payload: dict[str, Any]) -> Path:
    """Write one transcript JSON file."""
    directory = Path(output_dir) / "transcripts" / kind
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_safe(key)}.json"
    body = {"timestamp": datetime.now(timezone.utc).isoformat(), **payload}
    path.write_text(json.dumps(body, indent=2, default=str))
    return path
