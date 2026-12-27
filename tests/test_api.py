"""The web API from outside: uploads, deleting and streamed answers, with a stand-in model."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessageChunk

from app.config import get_settings
from app.main import app
from app.rag import chain, vectordb
from app.rag.chain import _text


@pytest.fixture
def client(isolated_chroma):
    return TestClient(app)  # without "with", so the demo paper is not indexed


def upload(client, *files):
    return client.post("/api/upload", files=[("files", (name, data, "application/pdf")) for name, data in files]).json()


def ask(client, message="What does attention compute?", session="s1"):
    body = client.post("/api/chat", json={"session_id": session, "message": message}).text
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


@pytest.mark.parametrize("path", ["/", "/chat", "/documents", "/api/stats"])
def test_pages_open(client, path):
    assert client.get(path).status_code == 200


def test_upload_list_and_delete(client, sample_pdf):
    assert upload(client, ("paper.pdf", sample_pdf.read_bytes()))[0]["status"] == "ok"
    assert client.get("/api/documents").json()[0]["page_count"] == 3
    assert (get_settings().upload_path / "paper.pdf").exists()
    assert client.delete("/api/documents/paper.pdf").status_code == 200
    assert client.get("/api/documents").json() == []
    assert list(get_settings().upload_path.iterdir()) == []


def test_one_bad_file_does_not_stop_the_others(client, sample_pdf):
    results = upload(client, ("bad.pdf", b"not a pdf"), ("notes.txt", b"x"), ("good.pdf", sample_pdf.read_bytes()))
    assert [r["status"] for r in results] == ["error", "error", "ok"]
    assert [d["source"] for d in client.get("/api/documents").json()] == ["good.pdf"]


def test_a_broken_new_version_keeps_the_old_one(client, sample_pdf, monkeypatch):
    data = sample_pdf.read_bytes()
    upload(client, ("paper.pdf", data))
    upload(client, ("paper.pdf", b"broken"))

    def no_network(chunks):
        raise ConnectionError

    with monkeypatch.context() as patch:
        patch.setattr(vectordb, "add_documents", no_network)
        assert upload(client, ("paper.pdf", data))[0]["status"] == "error"
    assert client.get("/api/documents").json()[0]["page_count"] == 3
    assert (get_settings().upload_path / "paper.pdf").read_bytes() == data


def test_a_shorter_new_version_leaves_no_old_pages(client, sample_pdf, long_page_pdf):
    upload(client, ("paper.pdf", sample_pdf.read_bytes()))
    upload(client, ("paper.pdf", long_page_pdf.read_bytes()))
    assert client.get("/api/documents").json()[0]["page_count"] == 1


def test_a_large_file_is_refused(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    assert "larger" in upload(client, ("big.pdf", b"xx"))[0]["detail"]


@pytest.mark.parametrize("name", ["..%5Csecret.txt", "..%5C..%5Csecret.txt", "C:secret.txt", "..", "%2E%2E%2Fsecret.txt"])
def test_only_files_in_the_library_can_be_deleted(client, name):
    secret = get_settings().upload_path.parent / "secret.txt"
    secret.write_text("keep me")
    assert client.delete(f"/api/documents/{name}").status_code >= 400
    assert secret.exists()


def test_an_answer_is_streamed_with_its_pages(client, sample_pdf, monkeypatch):
    upload(client, ("paper.pdf", sample_pdf.read_bytes()))
    monkeypatch.setattr(chain, "get_llm", lambda: FakeListChatModel(responses=["Weighted sums [paper.pdf, p.1]"]))
    events = ask(client)
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Weighted sums [paper.pdf, p.1]"
    assert {"source": "paper.pdf", "page": 1} in [
        {"source": c["source"], "page": c["page"]} for e in events if e["type"] == "citations" for c in e["citations"]
    ]
    assert events[-1]["type"] == "done"
    assert len(client.get("/api/history/s1").json()) == 2


def test_a_failure_reaches_the_reader_without_details(client, monkeypatch):
    def broken():
        raise RuntimeError("key sk-secret is wrong")

    monkeypatch.setattr(chain, "get_llm", broken)
    events = ask(client, session="s2")
    assert events[-1]["type"] == "error" and "sk-secret" not in events[-1]["text"]


def test_thinking_is_not_shown_as_answer():
    message = AIMessageChunk(content=[{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Yes"}])
    assert _text(message) == "Yes"


def test_claude_gets_no_temperature(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "anthropic_api_key", "test")
    from app.config import get_llm

    llm = get_llm()
    assert llm.model == "claude-haiku-5-5" and llm.temperature is None
