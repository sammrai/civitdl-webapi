"""Falling back to civarchive.com when Civitai cannot serve a version."""

import hashlib
import json
import time

from unittest.mock import MagicMock, patch

import pytest

from fastapi import HTTPException
from fastapi.testclient import TestClient

from helpers.core.utils import APIException

from app import civarchive, utils
from app.main import app

BODY = b"safetensors body"
SHA256 = hashlib.sha256(BODY).hexdigest()
HF_URL = "https://huggingface.co/someone/repo/resolve/main/st-real-h3.safetensors"
CIVITAI_URL = "https://civitai.com/api/download/models/3482563"

# Trimmed from https://civarchive.com/api/models/2979125?modelVersionId=3482563
ARCHIVED = {
    "id": 2979125,
    "name": "ST-REAL-H3",
    "type": "LORA",
    "description": "<p>model</p>",
    "username": "someone",
    "creator_username": "someone",
    "is_nsfw": True,
    "nsfw_level": 60,
    "tags": ["concept"],
    "version": {
        "id": 3482563,
        "modelId": 2979125,
        "name": "Oral-ejac",
        "baseModel": "MiniMax H3",
        "baseModelType": "Standard",
        "createdAt": "2026-11-21T13:00:22.746Z",
        "downloadCount": 1872,
        "trigger": [],
        "files": [{
            "id": 3389594,
            "name": "LoRA.safetensors",
            "type": "Model",
            "sizeKB": len(BODY) / 1024,
            "sha256": SHA256,
            "is_primary": False,
            "mirrors": [
                {"filename": "LoRA.safetensors", "url": CIVITAI_URL,
                 "source": "civitai", "deletedAt": None,
                 "is_gated": False, "is_paid": False},
                {"filename": "st-real-h3.safetensors", "url": HF_URL,
                 "source": "huggingface", "deletedAt": None,
                 "is_gated": False, "is_paid": False},
            ],
        }],
        "download_url": "/api/download/models/3482563",
    },
}

CIVITAI_METADATA = {
    "model_id": "2979125",
    "version_id": "3482563",
    "model_dict": {"id": 2979125, "name": "ST-REAL-H3", "type": "LORA"},
    "version_dict": {"id": 3482563, "downloadUrl": CIVITAI_URL,
                     "files": [{"primary": True, "name": "LoRA.safetensors",
                                "sizeKB": len(BODY) / 1024}]},
}


class FakeResponse:
    def __init__(self, status, payload=None, body=b""):
        self.status_code = status
        self._payload = payload
        self._body = body

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=1):
        yield self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeArchive:
    """civarchive.com and the mirrors it points at."""

    def __init__(self, archived=ARCHIVED, body=BODY, mirror_status=200):
        self.archived = archived
        self.body = body
        self.mirror_status = mirror_status
        self.fetched = []

    def get(self, url, params=None, stream=False, timeout=None):
        self.fetched.append(url)
        if url.startswith(civarchive.CIVARCHIVE_URL):
            return FakeResponse(200, self.archived)
        if url == HF_URL:
            return FakeResponse(self.mirror_status, body=self.body)
        raise AssertionError(f"asked {url}, which the fallback must not touch")


@pytest.fixture
def archive(monkeypatch, tmp_path):
    fake = FakeArchive()
    monkeypatch.setattr(civarchive, "CIVARCHIVE_FALLBACK", True)
    monkeypatch.setattr(civarchive.requests, "get", lambda *a, **k: fake.get(*a, **k))
    monkeypatch.setattr(utils, "MODEL_ROOT_PATH", str(tmp_path))
    monkeypatch.setitem(utils.MODEL_TYPE_TO_FOLDER, "lora", str(tmp_path))
    return fake


@pytest.fixture
def civitdl():
    with patch.object(utils, "wrap_cli_args", return_value={"source_strings": [], "rootdir": "/data"}), \
            patch.object(utils, "BatchOptions", MagicMock()), \
            patch.object(utils, "batch_download") as batch_download:
        yield batch_download


def civitai_is_gone():
    return patch.object(utils, "get_safe_metadata", side_effect=APIException(404, "gone"))


def model_dir(tmp_path):
    return tmp_path / "ST-REAL-H3-mid_2979125-vid_3482563"


def assert_downloaded(model, tmp_path):
    assert model.model_id == 2979125 and model.version_id == 3482563
    assert model.filename == "LoRA-mid_2979125-vid_3482563.safetensors"
    assert model.model_type.value == "lora"
    assert model.name == "ST-REAL-H3"
    assert model.base_model == "MiniMax H3"
    assert model.sha256 == SHA256.upper()
    assert (model_dir(tmp_path) / model.filename).read_bytes() == BODY
    assert not (model_dir(tmp_path) / ".tmp").exists()


# --- metadata -----------------------------------------------------------------

def test_metadata_takes_civitais_shape(archive):
    metadata = civarchive.fetch_metadata(2979125, 3482563, 1)

    assert metadata["model_id"] == "2979125" and metadata["version_id"] == "3482563"
    assert metadata["model_dict"]["type"] == "LORA"
    assert metadata["model_dict"]["modelVersions"][0] is metadata["version_dict"]
    file = metadata["version_dict"]["files"][0]
    assert file["hashes"] == {"SHA256": SHA256.upper()}
    assert file["sizeKB"] == len(BODY) / 1024


def test_another_version_is_not_taken_for_the_one_asked(archive):
    """civarchive answers an unknown version with some other version, and 200."""
    with pytest.raises(civarchive.CivarchiveUnavailable):
        civarchive.fetch_metadata(2979125, 1, 1)


def test_civarchive_not_having_it_keeps_civitais_error(archive):
    archive.get = lambda *a, **k: FakeResponse(404, {})
    with civitai_is_gone(), pytest.raises(HTTPException) as excinfo:
        utils._civitdl(2979125, 3482563)

    assert excinfo.value.status_code == 404
    assert excinfo.value.detail == "Model not found on Civitai."


# --- downloading --------------------------------------------------------------

def test_a_version_civitai_lost_comes_from_a_mirror(archive, civitdl, tmp_path):
    with civitai_is_gone():
        model = utils._civitdl(2979125, 3482563, "key")

    assert_downloaded(model, tmp_path)
    assert civitdl.call_count == 0
    assert HF_URL in archive.fetched
    assert CIVITAI_URL not in archive.fetched


def test_a_download_civitai_refused_comes_from_a_mirror(archive, civitdl, tmp_path):
    """Civitai has the metadata but will not hand over the file."""
    def refused(*args, **kwargs):
        res = MagicMock(status_code=401)
        res.json.return_value = {"message": "disabled"}
        with patch("requests.Session.get", return_value=res):
            kwargs["batchOptions"].session.get(CIVITAI_URL)

    civitdl.side_effect = refused
    with patch.object(utils, "get_safe_metadata", return_value=CIVITAI_METADATA):
        model = utils._civitdl(2979125, 3482563, "key")

    assert civitdl.call_count == 1
    assert_downloaded(model, tmp_path)


def test_a_mirror_with_the_wrong_bytes_is_not_kept(archive, civitdl, tmp_path):
    """And the error is Civitai's, as it was before the fallback existed."""
    archive.body = b"something else entirely"
    with civitai_is_gone(), pytest.raises(HTTPException) as excinfo:
        utils._civitdl(2979125, 3482563, "key")

    assert excinfo.value.status_code == 404
    assert not model_dir(tmp_path).exists()


def test_a_rate_limit_stays_a_429_when_civarchive_cannot_help(archive, civitdl):
    """A client that backs off on 429 must still see one."""
    archive.mirror_status = 503
    with patch.object(utils, "get_safe_metadata", side_effect=APIException(429, "slow")), \
            pytest.raises(HTTPException) as excinfo:
        utils._civitdl(2979125, 3482563, "key")

    assert excinfo.value.status_code == 429
    assert excinfo.value.detail == utils.RATE_LIMITED


def test_with_no_primary_the_model_file_is_taken_not_the_first(archive, civitdl, tmp_path):
    archived = json.loads(json.dumps(ARCHIVED))
    archived["version"]["files"].insert(0, {
        "name": "training_data.zip", "type": "Training Data",
        "sizeKB": 1, "sha256": "0" * 64, "is_primary": False, "mirrors": []})
    archive.archived = archived
    with civitai_is_gone():
        model = utils._civitdl(2979125, 3482563, "key")

    assert_downloaded(model, tmp_path)


def test_civitais_refusal_is_still_what_is_reported(archive, civitdl, tmp_path):
    archive.mirror_status = 404

    def refused(*args, **kwargs):
        res = MagicMock(status_code=401)
        res.json.return_value = {"message": "disabled"}
        with patch("requests.Session.get", return_value=res):
            kwargs["batchOptions"].session.get(CIVITAI_URL)

    civitdl.side_effect = refused
    with patch.object(utils, "get_safe_metadata", return_value=CIVITAI_METADATA), \
            pytest.raises(HTTPException) as excinfo:
        utils._civitdl(2979125, 3482563, "key")

    assert excinfo.value.status_code == 401
    assert excinfo.value.detail == "disabled"


def test_only_civitai_mirrors_means_nothing_to_try(archive, civitdl):
    archived = json.loads(json.dumps(ARCHIVED))
    archived["version"]["files"][0]["mirrors"].pop()
    archive.archived = archived
    with civitai_is_gone(), pytest.raises(HTTPException) as excinfo:
        utils._civitdl(2979125, 3482563, "key")

    assert excinfo.value.status_code == 404
    assert CIVITAI_URL not in archive.fetched


def test_switched_off_civitai_errors_stay_as_they_were(archive, civitdl, monkeypatch):
    monkeypatch.setattr(civarchive, "CIVARCHIVE_FALLBACK", False)
    with civitai_is_gone(), pytest.raises(HTTPException) as excinfo:
        utils._civitdl(2979125, 3482563, "key")

    assert excinfo.value.status_code == 404
    assert archive.fetched == []


def test_the_async_task_falls_back_too(archive, civitdl, tmp_path):
    client = TestClient(app)
    with civitai_is_gone():
        task_id = client.post("/models/2979125/versions/3482563/async").json()["task_id"]
        deadline = time.time() + 10
        while time.time() < deadline:
            body = client.get(f"/status/{task_id}").json()
            if body["status"] in ("finished", "failed"):
                break
            time.sleep(0.05)

    assert body["status"] == "finished", body
    assert body["model_name"] == "ST-REAL-H3"
    assert body["result"]["filename"] == "LoRA-mid_2979125-vid_3482563.safetensors"
    assert (model_dir(tmp_path) / "LoRA-mid_2979125-vid_3482563.safetensors").exists()
