import React from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { useAuth } from "../lib/auth.jsx";

export default function AppLayout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  async function handleLogout() {
    await logout();
    navigate("/login");
  }

  return (
    <div className="platform-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <h1 className="wordmark">IndicQA Platform</h1>
          <span className="sidebar-sub">Multilingual Knowledge QA</span>
        </div>
        <nav className="sidebar-nav" aria-label="Main navigation">
          <NavLink to="/dashboard" className="nav-item">Dashboard</NavLink>
          <NavLink to="/qa" className="nav-item">Ask Questions</NavLink>
          <NavLink to="/workspaces" className="nav-item">Workspaces</NavLink>
          <NavLink to="/knowledge-bases" className="nav-item">Knowledge Bases</NavLink>
          <NavLink to="/history" className="nav-item">Query History</NavLink>
          <NavLink to="/intelligence" className="nav-item">Document Intelligence</NavLink>
          {user?.role === "admin" && (
            <NavLink to="/admin" className="nav-item">Admin Dashboard</NavLink>
          )}
          <NavLink to="/settings" className="nav-item">Profile &amp; Settings</NavLink>
        </nav>
        <div className="sidebar-footer">
          <div className="user-chip">
            <div className="user-name">{user?.full_name}</div>
            <div className="user-email">{user?.email}</div>
          </div>
          <button type="button" className="btn-secondary full-width" onClick={handleLogout}>
            Sign out
          </button>
        </div>
      </aside>
      <main className="platform-main">
        <Outlet />
      </main>
    </div>
  );
}
