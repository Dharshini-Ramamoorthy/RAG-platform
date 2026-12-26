import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { apiFetch } from "../lib/api.js";
import { useAuth } from "../lib/auth.jsx";

export default function DashboardPage() {
  const { user } = useAuth();
  const [workspaces, setWorkspaces] = useState([]);
  const [kbs, setKbs] = useState([]);
  const [history, setHistory] = useState([]);
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      apiFetch("/api/v1/workspaces"),
      apiFetch("/api/v1/knowledge-bases"),
      apiFetch("/api/v1/history?limit=5"),
      apiFetch("/api/health").catch(() => null),
    ])
      .then(([ws, kb, h, hl]) => {
        setWorkspaces(ws);
        setKbs(kb);
        setHistory(h);
        setHealth(hl);
      })
      .catch((err) => setError(err.message));
  }, []);

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h2 className="page-title">Welcome back, {user?.full_name}</h2>
          <p className="muted">Overview of your workspaces, knowledge bases, and recent questions.</p>
        </div>
        <Link to="/qa" className="btn-ask link-btn">Ask a question</Link>
      </div>
      {error && <div className="notice">{error}</div>}
      <div className="stat-grid">
        <div className="card stat-card"><span className="muted">Workspaces</span><strong className="stat-num">{workspaces.length}</strong></div>
        <div className="card stat-card"><span className="muted">Knowledge Bases</span><strong className="stat-num">{kbs.length}</strong></div>
        <div className="card stat-card"><span className="muted">Recent Queries</span><strong className="stat-num">{history.length}</strong></div>
        <div className="card stat-card"><span className="muted">BGE Mode</span><strong className="stat-text">{health?.bge_mode || "—"}</strong></div>
      </div>

      <div className="two-col-grid">
        <div className="card">
          <div className="card-head">
            <h3>Knowledge Bases</h3>
            <Link to="/knowledge-bases" className="text-link">Manage</Link>
          </div>
          {kbs.length === 0 ? <p className="muted">No knowledge bases yet.</p> : (
            <ul className="compact-list">
              {kbs.slice(0, 6).map((kb) => (
                <li key={kb.id}>
                  <Link to={`/knowledge-bases/${kb.id}`} className="text-link">{kb.name}</Link>
                  <span className="badge">{kb.is_builtin ? "Built-in · Read-only" : `${kb.document_count} docs`}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
        <div className="card">
          <div className="card-head">
            <h3>Recent Queries</h3>
            <Link to="/history" className="text-link">View all</Link>
          </div>
          {history.length === 0 ? <p className="muted">No questions asked yet.</p> : (
            <ul className="compact-list">
              {history.map((h) => (
                <li key={h.id}>
                  <span className="ellipsis">{h.question}</span>
                  <span className={`badge ${h.low_confidence ? "warn" : "ok"}`}>
                    {h.low_confidence ? "Abstained" : h.predicted_language}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}
