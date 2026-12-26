import React, { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { apiFetch } from "../lib/api.js";

export function WorkspacesPage() {
  const [items, setItems] = useState([]);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [error, setError] = useState("");

  async function load() {
    try {
      setItems(await apiFetch("/api/v1/workspaces"));
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => { load(); }, []);

  async function create(e) {
    e.preventDefault();
    setError("");
    try {
      await apiFetch("/api/v1/workspaces", { method: "POST", body: JSON.stringify({ name, description }) });
      setName("");
      setDescription("");
      load();
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="page-container">
      <h2 className="page-title">Workspaces</h2>
      <p className="muted">Isolate knowledge bases and collaborate with owner, editor, and viewer permissions.</p>
      {error && <div className="notice">{error}</div>}
      <form onSubmit={create} className="card inline-form">
        <input className="text-input" placeholder="Workspace name" required value={name} onChange={(e) => setName(e.target.value)} />
        <input className="text-input" placeholder="Description (optional)" value={description} onChange={(e) => setDescription(e.target.value)} />
        <button type="submit" className="btn-ask">Create workspace</button>
      </form>
      <div className="card">
        <table className="data-table">
          <thead><tr><th>Name</th><th>Your role</th><th>Members</th><th>Knowledge bases</th><th></th></tr></thead>
          <tbody>
            {items.map((ws) => (
              <tr key={ws.id}>
                <td><strong>{ws.name}</strong><div className="muted small">{ws.description}</div></td>
                <td><span className="badge">{ws.role}</span></td>
                <td>{ws.member_count}</td>
                <td>{ws.kb_count}</td>
                <td className="right"><Link to={`/workspaces/${ws.id}`} className="text-link">Manage</Link></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function WorkspaceDetailPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [ws, setWs] = useState(null);
  const [email, setEmail] = useState("");
  const [role, setRole] = useState("viewer");
  const [msg, setMsg] = useState("");
  const [error, setError] = useState("");

  async function load() {
    try {
      setWs(await apiFetch(`/api/v1/workspaces/${id}`));
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => { load(); }, [id]);

  async function invite(e) {
    e.preventDefault();
    setError("");
    setMsg("");
    try {
      const res = await apiFetch(`/api/v1/workspaces/${id}/invitations`, {
        method: "POST",
        body: JSON.stringify({ email, role }),
      });
      setMsg(`Member status: ${res.status} (${res.email} as ${res.role}).`);
      setEmail("");
      load();
    } catch (err) {
      setError(err.message);
    }
  }

  async function removeMember(userId) {
    await apiFetch(`/api/v1/workspaces/${id}/members/${userId}`, { method: "DELETE" }).catch((err) => setError(err.message));
    load();
  }

  async function deleteWs() {
    if (!window.confirm("Delete this workspace and all its knowledge bases?")) return;
    await apiFetch(`/api/v1/workspaces/${id}`, { method: "DELETE" });
    navigate("/workspaces");
  }

  if (!ws) return <div className="page-container">{error ? <div className="notice">{error}</div> : <p className="muted">Loading workspace...</p>}</div>;

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h2 className="page-title">{ws.name}</h2>
          <p className="muted">{ws.description || "No description"} · Your role: <strong>{ws.role}</strong></p>
        </div>
        {ws.role === "owner" && <button type="button" className="btn-secondary" onClick={deleteWs}>Delete workspace</button>}
      </div>
      {error && <div className="notice">{error}</div>}
      {msg && <div className="notice success">{msg}</div>}
      {ws.role === "owner" && (
        <form onSubmit={invite} className="card inline-form">
          <input type="email" required className="text-input" placeholder="Invite user email" value={email} onChange={(e) => setEmail(e.target.value)} />
          <select className="text-input narrow" value={role} onChange={(e) => setRole(e.target.value)}>
            <option value="viewer">Viewer</option>
            <option value="editor">Editor</option>
            <option value="owner">Owner</option>
          </select>
          <button type="submit" className="btn-ask">Invite member</button>
        </form>
      )}
      <div className="card">
        <h3>Members</h3>
        <table className="data-table">
          <thead><tr><th>Name</th><th>Email</th><th>Role</th><th></th></tr></thead>
          <tbody>
            {ws.members.map((m) => (
              <tr key={m.id}>
                <td>{m.full_name}</td>
                <td>{m.email}</td>
                <td><span className="badge">{m.role}</span></td>
                <td className="right">
                  {ws.role === "owner" && m.user_id !== ws.owner_id && (
                    <button type="button" className="ghost-btn" onClick={() => removeMember(m.user_id)}>Remove</button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
