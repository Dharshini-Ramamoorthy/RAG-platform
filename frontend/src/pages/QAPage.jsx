import React, { useEffect, useState } from "react";
import { apiFetch } from "../lib/api.js";

const KB_PREF_KEY = "indicqa_selected_kb_ids";

function loadSavedKbIds() {
  try {
    const raw = localStorage.getItem(KB_PREF_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.map(Number).filter(Number.isFinite) : null;
  } catch {
    return null;
  }
}

function HighlightedPassage({ text, span }) {
  if (!span || !span.trim()) return <>{text}</>;
  const idx = text.indexOf(span.trim());
  if (idx === -1) return <>{text}</>;
  return (
    <>
      {text.slice(0, idx)}
      <mark className="editorial-mark">{span.trim()}</mark>
      {text.slice(idx + span.trim().length)}
    </>
  );
}

export default function QAPage() {
  const [kbs, setKbs] = useState([]);
  const [selectedKbIds, setSelectedKbIds] = useState([]);
  const [question, setQuestion] = useState("");
  const [useCustomContext, setUseCustomContext] = useState(false);
  const [customContext, setCustomContext] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    apiFetch("/api/v1/knowledge-bases")
      .then((list) => {
        setKbs(list);
        const availableIds = new Set(list.map((k) => k.id));
        const saved = loadSavedKbIds();
        const validSaved = saved ? saved.filter((id) => availableIds.has(id)) : [];
        if (validSaved.length > 0) {
          setSelectedKbIds(validSaved);
        } else if (list.length > 0) {
          setSelectedKbIds([list[0].id]);
        }
      })
      .catch(() => {});
  }, []);

  function toggleKb(id) {
    setSelectedKbIds((prev) => {
      const next = prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id];
      try {
        localStorage.setItem(KB_PREF_KEY, JSON.stringify(next));
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }

  async function ask(e) {
    e.preventDefault();
    if (!question.trim() || loading) return;
    setLoading(true);
    setError("");
    try {
      const data = await apiFetch("/api/v1/qa/ask", {
        method: "POST",
        body: JSON.stringify({
          question: question.trim(),
          knowledge_base_ids: useCustomContext ? [] : selectedKbIds,
          custom_context: useCustomContext ? customContext.trim() || null : null,
        }),
      });
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page-container">
      <h2 className="page-title">Ask Questions</h2>
      <p className="muted">Choose which knowledge base to search, or provide a custom passage.</p>

      <form onSubmit={ask} className="composer">
        <textarea
          className="composer-textarea"
          rows={3}
          placeholder="Ask in any of the 11 Indic languages or English..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
        />
        {useCustomContext && (
          <div className="composer-context">
            <label className="context-label">Custom passage</label>
            <textarea
              className="context-input"
              rows={4}
              value={customContext}
              onChange={(e) => setCustomContext(e.target.value)}
            />
          </div>
        )}
        <div className="composer-footer">
          <div className="composer-controls">
            <label className="check-control">
              <input
                type="checkbox"
                checked={useCustomContext}
                onChange={(e) => setUseCustomContext(e.target.checked)}
              />
              <span>Custom passage</span>
            </label>
          </div>
          <button type="submit" disabled={loading || !question.trim()} className="btn-ask">
            {loading ? "Reading..." : "Ask"}
          </button>
        </div>
      </form>

      {!useCustomContext && kbs.length > 0 && (
        <div className="kb-picker">
          <span className="muted small">Knowledge bases:</span>
          {kbs.map((kb) => (
            <label key={kb.id} className="check-control pill-check">
              <input
                type="checkbox"
                checked={selectedKbIds.includes(kb.id)}
                onChange={() => toggleKb(kb.id)}
              />
              <span>{kb.name}</span>
            </label>
          ))}
        </div>
      )}

      {error && <div className="notice">{error}</div>}

      {result && (
        <div className="qa-result">
          <section className="answer-section">
            <div className="answer-kicker">
              {result.low_confidence
                ? `Insufficient Evidence · ${result.predicted_language}`
                : `Answer · ${result.predicted_language}`}
            </div>
            {result.low_confidence ? (
              <div className="notice answer-warning" role="alert">
                <strong>No answer found in the provided passages.</strong>{" "}
                {result.evidence_warning || "Evidence was insufficient to answer reliably."}
              </div>
            ) : (
              <p className="answer-body">{result.answer}</p>
            )}
            <div className="meta-row muted small">
              <span>Total: {result.total_ms} ms</span>
              <span>BGE: {result.stage_timings_ms?.bge_reranking_ms} ms</span>
              <span>Reader: {result.stage_timings_ms?.xlmr_reader_ms} ms</span>
              <span>Reason: {result.retrieval_config?.abstain_reason || "answered"}</span>
            </div>
          </section>

          {result.passages?.length > 0 && (
            <section className="sources-section">
              <h3 className="sources-title">
                {result.low_confidence ? "Retrieved Passages (Low Relevance)" : "Supporting Evidence"}
              </h3>
              <ol className="sources-list">
                {result.passages.map((p, idx) => (
                  <li
                    key={`${p.rank}-${p.passage_id}`}
                    className={`source-entry ${!result.low_confidence && p.selected ? "primary" : ""}`}
                  >
                    <span className="source-num tabular">{idx + 1}.</span>
                    <div className="source-passage">
                      <div className="muted small source-meta">
                        <span>{p.document_name || "Source"}</span>
                        {p.page_number != null && <span> · Page {p.page_number}</span>}
                        {p.bge_score != null && <span> · BGE {p.bge_score.toFixed(4)}</span>}
                      </div>
                      <HighlightedPassage text={p.text} span={result.low_confidence ? "" : p.answer_span} />
                    </div>
                  </li>
                ))}
              </ol>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
