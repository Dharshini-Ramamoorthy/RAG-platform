import React, { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useAuth } from "../lib/auth.jsx";

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function onSubmit(e) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      await login(email, password);
      navigate("/dashboard");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="auth-shell">
      <div className="auth-card">
        <Link to="/" className="wordmark auth-brand">IndicQA Platform</Link>
        <h2 className="page-title">Sign in</h2>
        <p className="muted">Access your multilingual workspaces and knowledge bases.</p>
        {error && <div className="notice">{error}</div>}
        <form onSubmit={onSubmit} className="stack-form">
          <label className="field">
            <span>Email</span>
            <input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} className="text-input" />
          </label>
          <label className="field">
            <span>Password</span>
            <input type="password" required value={password} onChange={(e) => setPassword(e.target.value)} className="text-input" />
          </label>
          <button type="submit" disabled={busy} className="btn-ask full-width">
            {busy ? "Signing in..." : "Sign in"}
          </button>
        </form>
        <p className="auth-switch">New here? <Link to="/register">Create an account</Link></p>
      </div>
    </div>
  );
}

export function RegisterPage() {
  const { register } = useAuth();
  const navigate = useNavigate();
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [preferredLanguage, setPreferredLanguage] = useState("auto");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function onSubmit(e) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      await register({
        full_name: fullName,
        email,
        password,
        preferred_language: preferredLanguage,
      });
      navigate("/dashboard");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="auth-shell">
      <div className="auth-card">
        <Link to="/" className="wordmark auth-brand">IndicQA Platform</Link>
        <h2 className="page-title">Create account</h2>
        <p className="muted">The first registered user becomes the platform administrator.</p>
        {error && <div className="notice">{error}</div>}
        <form onSubmit={onSubmit} className="stack-form">
          <label className="field">
            <span>Full name</span>
            <input type="text" required value={fullName} onChange={(e) => setFullName(e.target.value)} className="text-input" />
          </label>
          <label className="field">
            <span>Email</span>
            <input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} className="text-input" />
          </label>
          <label className="field">
            <span>Password (min 8 characters)</span>
            <input type="password" minLength={8} required value={password} onChange={(e) => setPassword(e.target.value)} className="text-input" />
          </label>
          <label className="field">
            <span>Preferred language</span>
            <select value={preferredLanguage} onChange={(e) => setPreferredLanguage(e.target.value)} className="text-input">
              <option value="auto">Auto-detect</option>
              <option value="hi">Hindi (hi)</option>
              <option value="bn">Bengali (bn)</option>
              <option value="ta">Tamil (ta)</option>
              <option value="te">Telugu (te)</option>
              <option value="mr">Marathi (mr)</option>
              <option value="gu">Gujarati (gu)</option>
              <option value="kn">Kannada (kn)</option>
              <option value="ml">Malayalam (ml)</option>
              <option value="or">Odia (or)</option>
              <option value="pa">Punjabi (pa)</option>
              <option value="as">Assamese (as)</option>
              <option value="en">English (en)</option>
            </select>
          </label>
          <button type="submit" disabled={busy} className="btn-ask full-width">
            {busy ? "Creating account..." : "Create account"}
          </button>
        </form>
        <p className="auth-switch">Already have an account? <Link to="/login">Sign in</Link></p>
      </div>
    </div>
  );
}
