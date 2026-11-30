import io
import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    router_path = (
        os.path.expanduser(
            "~/agrivision-multicrop-data/integration/"
            "multicrop_router_v1.py"
        )
    )

    if not os.path.isfile(router_path):
        pytest.skip("Experimental router unavailable")

    monkeypatch.setenv(
        "AGRIVISION_MULTICROP_ROUTER_PATH",
        router_path,
    )

    from app.main import app

    # Verify registration through HTTP, not route repr().
    # The experimental feature is disabled by default.
    monkeypatch.delenv(
        "AGRIVISION_MULTICROP_EXPERIMENTAL",
        raising=False,
    )

    test_client = TestClient(app)

    monkeypatch.setenv(
        "AGRIVISION_MULTICROP_EXPERIMENTAL",
        "1",
    )

    response = test_client.get("/experimental/multicrop/")

    assert response.status_code == 200, (
        "Experimental router is not accessible. "
        "Ensure AGRIVISION_MULTICROP_ROUTER_PATH is set "
        "before importing app.main. "
        f"HTTP {response.status_code}: "
        f"{response.text[:200]}"
    )

    monkeypatch.delenv(
        "AGRIVISION_MULTICROP_EXPERIMENTAL",
        raising=False,
    )

    return test_client


def upload(client, content, mime="image/png"):
    return client.post(
        "/experimental/multicrop/analyze",
        files={
            "file": (
                "test.png",
                io.BytesIO(content),
                mime,
            )
        },
    )


def test_disabled_page(client, monkeypatch):
    monkeypatch.delenv(
        "AGRIVISION_MULTICROP_EXPERIMENTAL",
        raising=False,
    )

    response = client.get("/experimental/multicrop/")

    assert response.status_code == 404


def test_enabled_page(client, monkeypatch):
    monkeypatch.setenv(
        "AGRIVISION_MULTICROP_EXPERIMENTAL",
        "1",
    )

    response = client.get("/experimental/multicrop/")

    assert response.status_code == 200
    assert "Multicrop Lab" in response.text
    assert "NOT FIELD VALIDATED" in response.text


@pytest.mark.parametrize(
    "content,mime,status",
    [
        (b"invalid", "image/png", 400),
        (b"", "image/png", 400),
        (b"hello", "text/plain", 415),
        (
            b"x" * (8 * 1024 * 1024 + 1),
            "image/png",
            413,
        ),
    ],
)
def test_html_errors(
    client,
    monkeypatch,
    content,
    mime,
    status,
):
    monkeypatch.setenv(
        "AGRIVISION_MULTICROP_EXPERIMENTAL",
        "1",
    )

    response = upload(client, content, mime)

    assert response.status_code == status
    assert "text/html" in response.headers["content-type"]
    assert "Unable to analyze image" in response.text
    assert 'role="alert"' in response.text


def test_json_api_preserved(client, monkeypatch):
    monkeypatch.setenv(
        "AGRIVISION_MULTICROP_EXPERIMENTAL",
        "1",
    )

    response = client.post(
        "/experimental/multicrop/predict",
        files={
            "file": (
                "invalid.png",
                io.BytesIO(b"invalid"),
                "image/png",
            )
        },
    )

    assert response.status_code == 400
    assert (
        response.json()["detail"]
        == "Invalid or unsafe image"
    )


def test_original_homepage(client):
    response = client.get("/")
    assert response.status_code == 200
