"""End-to-end automated tests for the IndicQA Knowledge Management Platform.

Uses an isolated temporary SQLite database and SKIP_MODEL_LOAD=true so all
auth, RBAC, workspace, KB, ingestion, chunking, query history, intelligence,
evaluation, and admin flows can be verified cleanly without touching MySQL or
reloading heavy models.
"""

import io
import os
import sys
import tempfile
from pathlib import Path

TMP_DIR = tempfile.mkdtemp(prefix="indicqa_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(TMP_DIR) / 'test.db'}"
os.environ["DB_AUTO_CREATE_TABLES"] = "true"
os.environ["SKIP_MODEL_LOAD"] = "true"
os.environ["UPLOAD_DIR"] = str(Path(TMP_DIR) / "uploads")
os.environ["INDEX_DIR"] = str(Path(TMP_DIR) / "indexes")
os.environ["JWT_SECRET_KEY"] = "test-secret-key-indicqa-platform"

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from database.base import Base  # noqa: E402
from database.session import engine, SessionLocal  # noqa: E402
import models.entities  # noqa: F401, E402
from app import app, ensure_builtin_indicqa_kb  # noqa: E402
from rag.engine import tokenize_bm25  # noqa: E402
from ingestion.extractor import chunk_pages, clean_text  # noqa: E402


def _setup():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        ensure_builtin_indicqa_kb(db)
    finally:
        db.close()


def test_full_platform_flow():
    _setup()
    with TestClient(app) as client:
        # 1. Health endpoint backward compatibility
        h = client.get("/api/health")
        assert h.status_code == 200
        hdata = h.json()
        for key in ("status", "device", "bge_mode", "bge_top_k", "bge_max_length", "no_answer_null_diff_threshold"):
            assert key in hdata, f"Missing health key: {key}"

        # 2. Register first user (becomes admin)
        r1 = client.post(
            "/api/v1/auth/register",
            json={"email": "admin@example.com", "full_name": "Admin User", "password": "StrongPassword123!"},
        )
        assert r1.status_code == 201, r1.text
        admin_tok = r1.json()["access_token"]
        admin_refresh = r1.json()["refresh_token"]
        admin_ws_id = r1.json()["default_workspace_id"]
        admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
        assert r1.json()["user"]["role"] == "admin"

        # 3. Register second regular user
        r2 = client.post(
            "/api/v1/auth/register",
            json={"email": "viewer@example.com", "full_name": "Viewer User", "password": "StrongPassword123!"},
        )
        assert r2.status_code == 201
        viewer_tok = r2.json()["access_token"]
        viewer_hdr = {"Authorization": f"Bearer {viewer_tok}"}
        assert r2.json()["user"]["role"] == "user"

        # 4. Protected endpoints reject anonymous & non-admin access
        assert client.get("/api/v1/workspaces").status_code == 401
        assert client.get("/api/v1/admin/overview", headers=viewer_hdr).status_code == 403
        assert client.get("/api/v1/admin/overview", headers=admin_hdr).status_code == 200

        # 5. Workspace cross-user isolation
        assert client.get(f"/api/v1/workspaces/{admin_ws_id}", headers=viewer_hdr).status_code == 403

        # 6. Invite second user as viewer
        inv = client.post(
            f"/api/v1/workspaces/{admin_ws_id}/invitations",
            json={"email": "viewer@example.com", "role": "viewer"},
            headers=admin_hdr,
        )
        assert inv.status_code == 201
        assert client.get(f"/api/v1/workspaces/{admin_ws_id}", headers=viewer_hdr).status_code == 200

        # 7. Built-in IndicQA KB is read-only
        kbs = client.get("/api/v1/knowledge-bases", headers=admin_hdr).json()
        builtin = next(k for k in kbs if k["is_builtin"])
        assert builtin["is_read_only"] is True
        assert client.delete(f"/api/v1/knowledge-bases/{builtin['id']}", headers=admin_hdr).status_code == 403

        # 8. Create custom KB (viewer denied, admin allowed)
        assert (
            client.post(
                "/api/v1/knowledge-bases",
                json={"workspace_id": admin_ws_id, "name": "Test KB"},
                headers=viewer_hdr,
            ).status_code
            == 403
        )
        kb_res = client.post(
            "/api/v1/knowledge-bases",
            json={"workspace_id": admin_ws_id, "name": "Tamil Notes", "tags": ["ta", "notes"]},
            headers=admin_hdr,
        )
        assert kb_res.status_code == 201, kb_res.text
        kb_id = kb_res.json()["id"]

        # 8b. Strict per-user isolation: second user's own KB is NOT visible to admin (and vice versa)
        viewer_ws_id = r2.json()["default_workspace_id"]
        vkb = client.post(
            "/api/v1/knowledge-bases",
            json={"workspace_id": viewer_ws_id, "name": "Viewer Private KB"},
            headers=viewer_hdr,
        )
        assert vkb.status_code == 201, vkb.text
        vkb_id = vkb.json()["id"]
        admin_kb_ids = [k["id"] for k in client.get("/api/v1/knowledge-bases", headers=admin_hdr).json()]
        assert vkb_id not in admin_kb_ids, "Admin must not see another user's private KB"
        assert client.get(f"/api/v1/knowledge-bases/{vkb_id}", headers=admin_hdr).status_code == 403

        # 9. Upload TXT document (also test rejection of unsupported extension)
        bad = client.post(
            f"/api/v1/knowledge-bases/{kb_id}/documents",
            files=[("files", ("evil.exe", b"MZ\x00\x00bad", "application/octet-stream"))],
            headers=admin_hdr,
        )
        assert bad.status_code == 400

        txt_content = (
            "Contact: student@example.edu | github.com/example-user\n\n"
            "பழந்தமிழ் சங்க இலக்கியத்தில் அகப்பொருள் பாடல்கள் குறிஞ்சி, முல்லை, மருதம், நெய்தல், பாலை "
            "என ஐந்து திணைகளாகப் பிரிக்கப்பட்டுள்ளன.\n\n"
            "The institute was established in 2018 and recorded 42 research papers."
        ).encode("utf-8")
        up = client.post(
            f"/api/v1/knowledge-bases/{kb_id}/documents",
            files=[("files", ("notes.txt", io.BytesIO(txt_content), "text/plain"))],
            headers=admin_hdr,
        )
        assert up.status_code == 202, up.text
        doc_id = up.json()["uploaded"][0]["id"]

        # Verify background ingestion completed
        kb_detail = client.get(f"/api/v1/knowledge-bases/{kb_id}", headers=admin_hdr).json()
        doc_info = next(d for d in kb_detail["documents"] if d["id"] == doc_id)
        assert doc_info["status"] == "ready", doc_info
        assert doc_info["passage_count"] >= 1

        # 10. Document intelligence (extractive overview & search)
        ov = client.get(f"/api/v1/intelligence/documents/{doc_id}/overview", headers=admin_hdr)
        assert ov.status_code == 200
        assert "2018" in ov.json()["dates"]
        assert "student@example.edu" in ov.json()["emails"]
        assert any("github.com/example-user" in u for u in ov.json()["urls"])

        srch = client.post(
            f"/api/v1/intelligence/documents/{doc_id}/search",
            json={"query": "திணைகளாகப்", "top_k": 3},
            headers=admin_hdr,
        )
        assert srch.status_code == 200
        assert len(srch.json()["matches"]) >= 1

        # 11. Refresh token rotation & logout
        ref = client.post("/api/v1/auth/refresh", json={"refresh_token": admin_refresh})
        assert ref.status_code == 200
        new_access = ref.json()["access_token"]
        new_refresh = ref.json()["refresh_token"]
        assert client.post("/api/v1/auth/refresh", json={"refresh_token": admin_refresh}).status_code == 401

        lo = client.post(
            "/api/v1/auth/logout",
            json={"refresh_token": new_refresh},
            headers={"Authorization": f"Bearer {new_access}"},
        )
        assert lo.status_code == 200

        # 12. Evaluation dataset creation
        eds = client.post(
            "/api/v1/evaluation/datasets",
            json={"name": "Smoke Eval"},
            headers=admin_hdr,
        )
        assert eds.status_code == 201
        assert len(client.get("/api/v1/evaluation/datasets", headers=admin_hdr).json()) >= 1


def test_unicode_indic_tokenization_and_chunking():
    assert tokenize_bm25("சங்க இலக்கியத்தில் எத்தனை திணைகள் உள்ளன?") == [
        "சங்க", "இலக்கியத்தில்", "எத்தனை", "திணைகள்", "உள்ளன"
    ]
    cleaned = clean_text("Hello   world\r\n\r\n\r\nNext paragraph.")
    assert cleaned == "Hello world\n\nNext paragraph."
    chunks = chunk_pages([(1, "A " * 500 + "\n\n" + "B " * 500)], target_chars=600, overlap_chars=100)
    assert len(chunks) >= 2
    assert all(c["page_number"] == 1 for c in chunks)
