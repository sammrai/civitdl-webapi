import pytest

from app import civarchive


@pytest.fixture(autouse=True)
def no_civarchive(monkeypatch):
    """Keep tests that make Civitai fail from asking the real civarchive.com.

    Tests of the fallback itself turn it back on (see test_civarchive.py).
    """
    monkeypatch.setattr(civarchive, "CIVARCHIVE_FALLBACK", False)
