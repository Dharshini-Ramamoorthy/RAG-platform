import React, { useEffect, useState } from "react";
import { apiFetch } from "../lib/api.js";
import { useAuth } from "../lib/auth.jsx";

export function HistoryPage() {
  const [items, setItems] = useState([]);
  const [search, setSearch] = useState("");
  const [error, setError] = useState("");

  async function load(q = "") {
    try {
      setItems(await apiFetch(`/api/v1/history${q ? `?search=${encodeURIComponent(q)}` : ""}`));
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => { load(); }, []);

  async function remove(id) {
    await apiFetch(`/api/v1/history/${id}`, { method: "DELETE" });
    load(search);
  }

  return (
    <div className="page-container">
      <h2 className="page-title">Query History</h2>
      {error && <div className="notice">{error}</div>}
      <form onSubmit={(e) => { e.preventDefault(); load(search); }} className="card inline-form">
        <input className="text-input" placeholder="Search previous questions..." value={search} onChange={(e) => setSearch(e.target.value)} />
        <button type="submit" className="btn-ask">Search</button>
      </form>
      <div className="card">
        {items.length === 0 ? <p className="muted">No matching queries found.</p> : (
          <table className="data-table">
            <thead><tr><th>Question</th><th>Lang</th><th>Answer</th><th>Latency</th><th></th></tr></thead>
            <tbody>
              {items.map((h) => (
                <tr key={h.id}>
                  <td><strong>{h.question}</strong></td>
                  <td><span className="badge">{h.predicted_language}</span></td>
                  <td>{h.low_confidence ? <span className="badge warn">Abstained</span> : h.answer}</td>
                  <td className="tabular">{h.total_ms} ms</td>
                  <td className="right"><button type="button" className="ghost-btn" onClick={() => remove(h.id)}>Delete</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

export function IntelligencePage() {
  const [kbs, setKbs] = useState([]);
  const [docs, setDocs] = useState([]);
  const [docId, setDocId] = useState("");
  const [overview, setOverview] = useState(null);
  const [searchQ, setSearchQ] = useState("");
  const [matches, setMatches] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    apiFetch("/api/v1/knowledge-bases").then(async (list) => {
      const custom = list.filter((k) => !k.is_builtin);
      setKbs(custom);
      const allDocs = [];
      for (const kb of custom) {
        const d = await apiFetch(`/api/v1/knowledge-bases/${kb.id}`);
        (d.documents || []).forEach((doc) => allDocs.push(doc));
      }
      setDocs(allDocs);
      if (allDocs.length > 0) setDocId(String(allDocs[0].id));
    }).catch((err) => setError(err.message));
  }, []);

  async function inspectDoc() {
    if (!docId) return;
    setError("");
    try {
      setOverview(await apiFetch(`/api/v1/intelligence/documents/${docId}/overview`));
    } catch (err) {
      setError(err.message);
    }
  }

  async function searchDoc(e) {
    e.preventDefault();
    if (!docId || !searchQ.trim()) return;
    const res = await apiFetch(`/api/v1/intelligence/documents/${docId}/search`, {
      method: "POST",
      body: JSON.stringify({ query: searchQ, top_k: 5 }),
    });
    setMatches(res.matches || []);
  }

  return (
    <div className="page-container">
      <h2 className="page-title">Document Intelligence</h2>
      <p className="muted">Extractive summaries, dates, numbers, and BM25 in-document search (no generative AI fabrication).</p>
      {error && <div className="notice">{error}</div>}
      {docs.length === 0 ? (
        <div className="card"><p className="muted">Upload a document to a custom knowledge base first to use Document Intelligence.</p></div>
      ) : (
        <>
          <div className="card inline-form">
            <select className="text-input" value={docId} onChange={(e) => setDocId(e.target.value)}>
              {docs.map((d) => <option key={d.id} value={d.id}>{d.filename} ({d.status})</option>)}
            </select>
            <button type="button" className="btn-ask" onClick={inspectDoc}>Generate extractive overview</button>
          </div>
          {overview && (
            <div className="card">
              <h3>{overview.filename}</h3>
              <p>{overview.summary}</p>
              <p className="muted small"><strong>Emails:</strong> {(overview.emails || []).join(", ") || "None detected"}</p>
              <p className="muted small"><strong>Links:</strong> {(overview.urls || []).join(", ") || "None detected"}</p>
              <p className="muted small"><strong>Dates:</strong> {overview.dates.join(", ") || "None detected"}</p>
              <p className="muted small"><strong>Numbers:</strong> {overview.numbers.join(", ") || "None detected"}</p>
            </div>
          )}
          <form onSubmit={searchDoc} className="card inline-form">
            <input className="text-input" placeholder="Search within selected document..." value={searchQ} onChange={(e) => setSearchQ(e.target.value)} />
            <button type="submit" className="btn-secondary">Search sections</button>
          </form>
          {matches.map((m) => (
            <div key={m.passage_id} className="card">
              <div className="muted small">Page {m.page_number ?? "—"} · BM25 {m.bm25_score}</div>
              <p>{m.text}</p>
            </div>
          ))}
        </>
      )}
    </div>
  );
}

export function EvaluationPage() {
  const [datasets, setDatasets] = useState([]);
  const [runs, setRuns] = useState([]);
  const [name, setName] = useState("");
  const [error, setError] = useState("");

  async function load() {
    try {
      const [ds, rs] = await Promise.all([apiFetch("/api/v1/evaluation/datasets"), apiFetch("/api/v1/evaluation/runs")]);
      setDatasets(ds);
      setRuns(rs);
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => { load(); }, []);

  async function createDs(e) {
    e.preventDefault();
    await apiFetch("/api/v1/evaluation/datasets", { method: "POST", body: JSON.stringify({ name }) });
    setName("");
    load();
  }

  async function runEval(id) {
    setError("");
    try {
      await apiFetch(`/api/v1/evaluation/datasets/${id}/run`, { method: "POST", body: JSON.stringify({}) });
      load();
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="page-container">
      <h2 className="page-title">Evaluation Centre</h2>
      <p className="muted">Track real Exact Match, Token F1, Recall@K, MRR, answerability accuracy, and stage latencies.</p>
      {error && <div className="notice">{error}</div>}
      <form onSubmit={createDs} className="card inline-form">
        <input className="text-input" placeholder="New evaluation dataset name" required value={name} onChange={(e) => setName(e.target.value)} />
        <button type="submit" className="btn-ask">Create dataset</button>
      </form>
      <div className="card">
        <h3>Datasets</h3>
        {datasets.length === 0 ? <p className="muted">No saved evaluation datasets yet.</p> : (
          <table className="data-table">
            <thead><tr><th>Name</th><th>Questions</th><th></th></tr></thead>
            <tbody>
              {datasets.map((d) => (
                <tr key={d.id}><td>{d.name}</td><td>{d.question_count}</td><td className="right"><button type="button" className="btn-secondary" onClick={() => runEval(d.id)}>Run evaluation</button></td></tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      <div className="card">
        <h3>Recent Evaluation Runs</h3>
        {runs.length === 0 ? <p className="muted">No evaluation runs yet.</p> : runs.map((r) => (
          <div key={r.id} className="eval-run-row">
            <strong>Run #{r.id}</strong> · EM: {((r.summary?.overall?.exact_match || 0) * 100).toFixed(1)}% · F1: {((r.summary?.overall?.token_f1 || 0) * 100).toFixed(1)}% · Answerability: {((r.summary?.overall?.answerability_accuracy || 0) * 100).toFixed(1)}%
          </div>
        ))}
      </div>
    </div>
  );
}

export function AdminPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    apiFetch("/api/v1/admin/overview").then(setData).catch((err) => setError(err.message));
  }, []);

  if (error) return <div className="page-container"><div className="notice">{error}</div></div>;
  if (!data) return <div className="page-container"><p className="muted">Loading admin overview...</p></div>;

  return (
    <div className="page-container">
      <h2 className="page-title">Admin Dashboard</h2>
      <div className="stat-grid">
        <div className="card stat-card"><span className="muted">Users</span><strong className="stat-num">{data.counts.users}</strong></div>
        <div className="card stat-card"><span className="muted">Workspaces</span><strong className="stat-num">{data.counts.workspaces}</strong></div>
        <div className="card stat-card"><span className="muted">Documents</span><strong className="stat-num">{data.counts.documents}</strong></div>
        <div className="card stat-card"><span className="muted">Failed Jobs</span><strong className="stat-num">{data.counts.failed_jobs}</strong></div>
      </div>
      <div className="card">
        <h3>Model Status</h3>
        <p className="muted small">
          Device: {data.model_status.device} · BGE Mode: {data.model_status.bge_mode} · top_k: {data.model_status.bge_top_k} · max_len: {data.model_status.bge_max_length} · Storage: {(data.storage_used_bytes / 1024).toFixed(1)} KB
        </p>
      </div>
      <div className="card">
        <h3>Audit Logs</h3>
        <table className="data-table">
          <thead><tr><th>Action</th><th>Resource</th><th>User ID</th><th>Time</th></tr></thead>
          <tbody>
            {data.audit_logs.map((a) => (
              <tr key={a.id}><td>{a.action}</td><td>{a.resource_type} {a.resource_id || ""}</td><td>{a.user_id ?? "—"}</td><td className="small muted">{a.created_at}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function SettingsPage() {
  const { user, setUser } = useAuth();
  const [fullName, setFullName] = useState(user?.full_name || "");
  const [preferredLanguage, setPreferredLanguage] = useState(user?.preferred_language || "auto");
  const [msg, setMsg] = useState("");

  async function save(e) {
    e.preventDefault();
    const updated = await apiFetch("/api/v1/auth/me", {
      method: "PATCH",
      body: JSON.stringify({ full_name: fullName, preferred_language: preferredLanguage }),
    });
    setUser(updated);
    localStorage.setItem("indicqa_user", JSON.stringify(updated));
    setMsg("Profile saved.");
  }

  return (
    <div className="page-container">
      <h2 className="page-title">Profile &amp; Settings</h2>
      {msg && <div className="notice success">{msg}</div>}
      <form onSubmit={save} className="card stack-form narrow-card">
        <label className="field"><span>Full name</span><input className="text-input" value={fullName} onChange={(e) => setFullName(e.target.value)} /></label>
        <label className="field"><span>Preferred language</span><input className="text-input" value={preferredLanguage} onChange={(e) => setPreferredLanguage(e.target.value)} /></label>
        <button type="submit" className="btn-ask">Save changes</button>
      </form>
    </div>
  );
}
