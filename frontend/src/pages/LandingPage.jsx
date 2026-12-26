import React from "react";
import { Link } from "react-router-dom";

export default function LandingPage() {
  return (
    <div className="landing-page">
      <header className="masthead">
        <div className="masthead-inner">
          <h1 className="wordmark">IndicQA Platform</h1>
          <div className="header-actions">
            <Link to="/login" className="btn-secondary link-btn">Sign in</Link>
            <Link to="/register" className="btn-ask link-btn">Create account</Link>
          </div>
        </div>
      </header>
      <section className="landing-hero editorial-column">
        <p className="answer-kicker">11 Indic Languages · Extractive Evidence-First QA</p>
        <h2 className="intro-title">Knowledge management and grounded answers across every Indian language.</h2>
        <p className="intro-subtitle">
          Organize workspaces, upload PDF, DOCX, and TXT documents, and query them alongside the built-in IndicQA corpus using hybrid BM25 + multilingual-e5-base retrieval, BGE reranking, and XLM-RoBERTa Large extractive QA with answerability abstention.
        </p>
        <div className="hero-actions">
          <Link to="/register" className="btn-ask link-btn">Get started</Link>
          <Link to="/login" className="btn-secondary link-btn">Sign in to workspace</Link>
        </div>
        <div className="feature-grid">
          <div className="card">
            <h3>Workspaces &amp; RBAC</h3>
            <p>Invite team members as owners, editors, or viewers with strict backend permission checks.</p>
          </div>
          <div className="card">
            <h3>Secure Ingestion</h3>
            <p>Upload PDF, DOCX, and TXT with magic-byte validation, page-number preservation, and versioned NumPy indexes.</p>
          </div>
          <div className="card">
            <h3>Honest Answerability</h3>
            <p>Reader null-logit margin checks and optional BGE thresholds abstain when evidence is insufficient.</p>
          </div>
        </div>
      </section>
    </div>
  );
}
