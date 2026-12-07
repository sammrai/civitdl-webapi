"""Fetch a model version from civarchive.com when Civitai cannot serve it.

civarchive.com keeps Civitai's metadata after a model is taken down or locked
behind Early Access, and lists for each file its SHA256 and the places it can
still be downloaded from (mostly HuggingFace). The file comes from one of those
mirrors and is kept only if its SHA256 matches.

What gets written is what civitdl writes, so the rest of the API cannot tell
the two apart: `<file stem>-mid_<id>-vid_<id>.<ext>` in the model directory and
the model's metadata, in Civitai's shape, under `extra_data-vid_<id>`.
"""

import hashlib
import json
import os
import shutil
from typing import Any, Dict, Optional

import requests

CIVARCHIVE_URL = "https://civarchive.com"
# "0" turns the fallback off: a download Civitai cannot serve then fails as before.
CIVARCHIVE_FALLBACK = os.getenv("CIVARCHIVE_FALLBACK", "1") != "0"
SOURCE = "civarchive"
MODEL_FILE_TYPES = ("Model", "Diffusion Model")


class CivarchiveUnavailable(Exception):
    """civarchive does not have the version, or none of its mirrors served it."""


def fetch_metadata(model_id: int, version_id: Optional[int], timeout) -> Dict[str, Any]:
    """The version's metadata, shaped like `utils.get_safe_metadata`'s.

    civarchive answers a version it does not have with another version of the
    same model, so the version it returns is checked against the one asked for.
    """
    try:
        res = requests.get(
            f"{CIVARCHIVE_URL}/api/models/{model_id}",
            params={"modelVersionId": version_id} if version_id else None,
            timeout=timeout,
        )
        model = res.json() if res.status_code == 200 else None
    except (requests.RequestException, ValueError) as error:
        raise CivarchiveUnavailable(f"civarchive: {error}") from error
    version = model.get("version") if isinstance(model, dict) else None
    if not isinstance(version, dict) or str(model.get("id")) != str(model_id) or (
            version_id and str(version.get("id")) != str(version_id)):
        raise CivarchiveUnavailable(
            f"civarchive has no version {version_id} of model {model_id}.")

    files = [{
        "name": f.get("name"),
        "type": f.get("type"),
        "sizeKB": f.get("sizeKB"),
        "primary": bool(f.get("is_primary")),
        "hashes": {"SHA256": f["sha256"].upper()} if f.get("sha256") else {},
        "mirrors": f.get("mirrors") or [],
    } for f in version.get("files") or []]
    # civarchive often marks no file primary, and utils falls back to the first
    # file, which may be training data. Make the first model file the primary.
    if not any(f["primary"] for f in files):
        first = next((f for f in files if f["type"] in MODEL_FILE_TYPES), None)
        if first:
            first["primary"] = True

    version_dict = {
        "id": version.get("id"),
        "name": version.get("name"),
        "baseModel": version.get("baseModel"),
        "baseModelType": version.get("baseModelType"),
        "createdAt": version.get("createdAt"),
        "description": version.get("description"),
        "trainedWords": version.get("trigger") or [],
        "files": files,
    }
    model_dict = {
        "id": model.get("id"),
        "name": model.get("name"),
        "type": model.get("type"),
        "description": model.get("description"),
        "tags": model.get("tags") or [],
        "nsfw": model.get("is_nsfw"),
        "nsfwLevel": model.get("nsfw_level"),
        "creator": {"username": model.get("creator_username")},
        "modelVersions": [version_dict],
    }
    return {
        "model_id": str(model.get("id")),
        "version_id": str(version.get("id")),
        "model_dict": model_dict,
        "version_dict": version_dict,
        "source": SOURCE,
    }


def download_model(metadata: Dict[str, Any], file: Dict[str, Any], model_dir: str,
                   timeout) -> str:
    """Download `file` of the version from its first mirror whose SHA256 matches.

    Civitai's own mirrors are skipped -- Civitai is why this runs -- and so are
    gated and paid ones, which need an account. The body goes to
    `model_dir/.tmp` first, where the async API reads its progress from.
    Returns the path of the model file.
    """
    name = os.path.basename(file.get("name") or "")
    sha256 = (file.get("hashes") or {}).get("SHA256", "").lower()
    if not sha256:
        raise CivarchiveUnavailable(f"civarchive lists no SHA256 for {name}.")
    urls = [
        m["url"] for m in file.get("mirrors") or []
        if m.get("url") and m.get("source") != "civitai"
        and not (m.get("deletedAt") or m.get("is_gated") or m.get("is_paid"))
    ]
    if not urls:
        raise CivarchiveUnavailable(f"civarchive lists no mirror outside Civitai for {name}.")

    stem, ext = os.path.splitext(name)
    target = os.path.join(
        model_dir, f"{stem}-mid_{metadata['model_id']}-vid_{metadata['version_id']}{ext}")
    tmp_dir = os.path.join(model_dir, ".tmp")
    part = os.path.join(tmp_dir, name)
    os.makedirs(tmp_dir, exist_ok=True)
    reasons = []
    try:
        for url in urls:
            print(f"Downloading {name} from {url}.")
            digest = hashlib.sha256()
            try:
                with requests.get(url, stream=True, timeout=timeout) as res:
                    if res.status_code != 200:
                        reasons.append(f"{url} answered {res.status_code}")
                        continue
                    with open(part, "wb") as f:
                        for chunk in res.iter_content(chunk_size=1024 * 1024):
                            f.write(chunk)
                            digest.update(chunk)
            except requests.RequestException as error:
                reasons.append(f"{url}: {error}")
                continue
            if digest.hexdigest() != sha256:
                reasons.append(f"{url} does not match the SHA256 civarchive lists")
                continue
            os.replace(part, target)
            _write_metadata(metadata, model_dir)
            return target
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    raise CivarchiveUnavailable("; ".join(reasons))


def _write_metadata(metadata: Dict[str, Any], model_dir: str) -> None:
    """The extra_data JSON civitdl would have written, unless it already did."""
    model_id, version_id = metadata["model_id"], metadata["version_id"]
    path = os.path.join(model_dir, f"extra_data-vid_{version_id}",
                        f"model_dict-mid_{model_id}-vid_{version_id}.json")
    if os.path.exists(path):
        return  # Civitai's own, from an attempt that got this far
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata["model_dict"], f, ensure_ascii=False, indent=2)
