import React, { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { apiFetch } from "../lib/api.js";

export function KnowledgeBasesPage() {
  const [kbs, setKbs] = useState([]);
  const [workspaces, setWorkspaces] = useState([]);
  const [workspaceId, setWorkspaceId] = useState("");
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [tags, setTags] = useState("");
  const [error, setError] = useState("");

  async function load() {
    try {
      const [kbList, wsList] = await Promise.all([
        apiFetch("/api/v1/knowledge-bases"),
        apiFetch("/api/v1/workspaces"),
      ]);
      setKbs(kbList);
      setWorkspaces(wsList);
      if (!workspaceId && wsList.length > 0) setWorkspaceId(String(wsList[0].id));
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => { load(); }, []);

  async function create(e) {
    e.preventDefault();
    setError("");
    try {
      await apiFetch("/api/v1/knowledge-bases", {
        method: "POST",
        body: JSON.stringify({
          workspace_id: Number(workspaceId),
          name,
          description,
          tags: tags.split(",").map((t) => t.trim()).filter(Boolean),
        }),
      });
      setName("");
      setDescription("");
      setTags("");
      load();
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="page-container">
      <h2 className="page-title">Knowledge Bases</h2>
      <p className="muted">The built-in IndicQA corpus stays read-only and separate from your uploaded documents.</p>
      {error && <div className="notice">{error}</div>}
      <form onSubmit={create} className="card inline-form">
        <select className="text-input narrow" required value={workspaceId} onChange={(e) => setWorkspaceId(e.target.value)}>
          {workspaces.map((ws) => <option key={ws.id} value={ws.id}>{ws.name}</option>)}
        </select>
        <input className="text-input" placeholder="Knowledge base name" required value={name} onChange={(e) => setName(e.target.value)} />
        <input className="text-input" placeholder="Tags (comma-separated)" value={tags} onChange={(e) => setTags(e.target.value)} />
        <input className="text-input" placeholder="Description" value={description} onChange={(e) => setDescription(e.target.value)} />
        <button type="submit" className="btn-ask">Create KB</button>
      </form>
      <div className="card">
        <table className="data-table">
          <thead><tr><th>Name</th><th>Type</th><th>Tags</th><th>Documents / Passages</th><th></th></tr></thead>
          <tbody>
            {kbs.map((kb) => (
              <tr key={kb.id}>
                <td><strong>{kb.name}</strong><div className="muted small">{kb.description}</div></td>
                <td><span className="badge">{kb.is_builtin ? "Built-in" : "Custom"}</span></td>
                <td>{(kb.tags || []).join(", ") || "—"}</td>
                <td>{kb.is_builtin ? `${kb.passage_count ?? 0} passages` : `${kb.document_count} docs`}</td>
                <td className="right"><Link to={`/knowledge-bases/${kb.id}`} className="text-link">Open</Link></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function KnowledgeBaseDetailPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [kb, setKb] = useState(null);
  const [files, setFiles] = useState([]);
  const [msg, setMsg] = useState("");
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);

  async function load() {
    try {
      setKb(await apiFetch(`/api/v1/knowledge-bases/${id}`));
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => { load(); }, [id]);

  async function upload(e) {
    e.preventDefault();
    if (!files.length) return;
    setError("");
    setMsg("");
    setUploading(true);
    try {
      const fd = new FormData();
      Array.from(files).forEach((f) => fd.append("files", f));
      const res = await apiFetch(`/api/v1/knowledge-bases/${id}/documents`, { method: "POST", body: fd });
      setMsg(`Uploaded ${res.uploaded.length} document(s). Processing started in the background.`);
      setFiles([]);
      load();
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  }

  async function reprocess(docId) {
    await apiFetch(`/api/v1/knowledge-bases/${id}/documents/${docId}/reprocess`, { method: "POST" });
    setMsg("Reprocessing queued.");
    load();
  }

  async function removeDoc(docId) {
    if (!window.confirm("Delete this document and rebuild the index?")) return;
    await apiFetch(`/api/v1/knowledge-bases/${id}/documents/${docId}`, { method: "DELETE" });
    load();
  }

  async function deleteKb() {
    if (!window.confirm("Delete this knowledge base and all its documents?")) return;
    await apiFetch(`/api/v1/knowledge-bases/${id}`, { method: "DELETE" });
    navigate("/knowledge-bases");
  }

  if (!kb) return <div className="page-container">{error ? <div className="notice">{error}</div> : <p className="muted">Loading knowledge base...</p>}</div>;

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h2 className="page-title">{kb.name}</h2>
          <p className="muted">{kb.description || "No description"} {kb.is_read_only && "· Read-only"}</p>
        </div>
        <div className="header-actions">
          <button type="button" className="btn-secondary" onClick={load}>Refresh</button>
          {!kb.is_builtin && <button type="button" className="btn-secondary" onClick={deleteKb}>Delete KB</button>}
        </div>
      </div>
      {error && <div className="notice">{error}</div>}
      {msg && <div className="notice success">{msg}</div>}
      {!kb.is_read_only && (
        <form onSubmit={upload} className="card inline-form">
          <input type="file" multiple accept=".pdf,.docx,.txt" onChange={(e) => setFiles(e.target.files)} />
          <button type="submit" disabled={uploading || !files.length} className="btn-ask">
            {uploading ? "Uploading..." : "Upload documents"}
          </button>
        </form>
      )}
      <div className="card">
        <h3>{kb.is_builtin ? "Built-in IndicQA Corpus" : "Documents"}</h3>
        {kb.is_builtin ? (
          <p className="muted">Contains {kb.passage_count} pre-indexed passages across 11 Indic languages. Query it directly from Ask Questions.</p>
        ) : kb.documents.length === 0 ? (
          <p className="muted">No documents uploaded yet. Upload PDF, DOCX, or TXT files above.</p>
        ) : (
          <table className="data-table">
            <thead><tr><th>Filename</th><th>Language</th><th>Pages</th><th>Passages</th><th>Status</th><th></th></tr></thead>
            <tbody>
              {kb.documents.map((d) => (
                <tr key={d.id}>
                  <td><strong>{d.filename}</strong>{d.error_message && <div className="muted small">{d.error_message}</div>}</td>
                  <td>{d.detected_language || "—"}</td>
                  <td>{d.page_number ?? d.page_count ?? "—"}</td>
                  <td>{d.passage_count}</td>
                  <td><span className={`badge ${d.status === "ready" ? "ok" : d.status === "failed" ? "warn" : ""}`}>{d.status}</span></td>
                  <td className="right">
                    <button type="button" className="ghost-btn" onClick={() => reprocess(d.id)}>Reprocess</button>
                    <button type="button" className="ghost-btn" onClick={() => removeDoc(d.id)}>Delete</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
