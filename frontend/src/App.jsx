import { useEffect, useMemo, useState } from "react";
import "./App.css";
import HistoryPanel from "./HistoryPanel.jsx";

const STEPS = [
  ["01", "Analyze", "Interpret the claim"],
  ["02", "Retrieve", "Find scientific evidence"],
  ["03", "Rerank", "Prioritize relevant passages"],
  ["04", "Verify", "Evaluate scientific NLI"],
  ["05", "Report", "Explain the assessment"],
];

const asText = (value) =>
  value == null ? "" : typeof value === "string" ? value : JSON.stringify(value);

function App() {
  const [claims, setClaims] = useState([]);
  const [query, setQuery] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [mode, setMode] = useState("dataset");
  const [customClaim, setCustomClaim] = useState("");
  const [health, setHealth] = useState(false);
  const [ready, setReady] = useState(false);
  const [modelInfo, setModelInfo] = useState(null);
  const [result, setResult] = useState(null);
  const [submittedClaim, setSubmittedClaim] = useState("");
  const [working, setWorking] = useState(false);
  const [error, setError] = useState("");
  const [tab, setTab] = useState("evidence");
  const [view, setView] = useState("verify");
  const [savedRecordId, setSavedRecordId] = useState(null);

  useEffect(() => {
    fetch("/claims.json")
      .then((response) => {
        if (!response.ok) throw new Error("Could not load SciFact claims");
        return response.json();
      })
      .then((data) => {
        if (!Array.isArray(data)) throw new Error("Unexpected claims format");
        setClaims(data);
        setSelectedId(String(data[0]?.id ?? ""));
      })
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    let active = true;

    async function check(path) {
      try {
        const response = await fetch(`/api${path}`, { cache: "no-store" });
        return {
          ok: response.ok,
          data: response.ok ? await response.json() : null,
        };
      } catch {
        return { ok: false, data: null };
      }
    }

    async function refresh() {
      const [api, model, info] = await Promise.all([
        check("/health"),
        check("/ready"),
        check("/model-info"),
      ]);
      if (!active) return;
      setHealth(api.ok);
      setReady(model.ok);
      setModelInfo(info.data);
    }

    refresh();
    const timer = setInterval(refresh, 15000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  const filteredClaims = useMemo(() => {
    const term = query.toLowerCase().trim();
    return claims.filter((entry) =>
      String(entry.claim).toLowerCase().includes(term) ||
      String(entry.id).includes(term)
    );
  }, [claims, query]);

  const selectedClaim = claims.find(
    (entry) => String(entry.id) === String(selectedId)
  );

  const claim = mode === "dataset"
    ? selectedClaim?.claim ?? ""
    : customClaim.trim();

  async function verify(event) {
    event.preventDefault();

    if (claim.length < 5 || claim.length > 2000) {
      setError("Enter a scientific claim between 5 and 2000 characters.");
      return;
    }

    setWorking(true);
    setError("");
    setResult(null);
    setSubmittedClaim(claim);
    setSavedRecordId(null);
    setTab("evidence");

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 900000);

    try {
      const response = await fetch("/api/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ claim }),
        signal: controller.signal,
      });

      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const payload = await response.json();
          if (payload.detail) detail = asText(payload.detail);
        } catch {
          // Keep the HTTP error.
        }
        throw new Error(detail);
      }

      setResult(await response.json());
    } catch (err) {
      setError(
        err.name === "AbortError"
          ? "Verification timed out. Check FastAPI logs."
          : err.message
      );
    } finally {
      clearTimeout(timeout);
      setWorking(false);
    }
  }

  function downloadResult() {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "verisci-verification.json";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const evidence = Array.isArray(result?.evidence) ? result.evidence : [];
  const paperIds = Array.isArray(result?.paper_ids) ? result.paper_ids : [];
  const verdict = String(result?.verdict ?? "").toUpperCase();
  const isSupport = ["SUPPORT", "SUPPORTS", "SUPPORTED"].includes(verdict);
  const isContradict = ["CONTRADICT", "CONTRADICTS", "REFUTES", "REFUTE"].includes(verdict);
  const verdictStyle = isSupport ? "support" : isContradict ? "contradict" : "uncertain";
  const confidence = Number(result?.confidence);
  const duration = Number(result?.latency_seconds);
  const modelVersion = modelInfo?.model_version ?? modelInfo?.version ?? "4";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-symbol">✳</div>
          <div>
            <div className="brand-name">VeriSci</div>
            <div className="brand-caption">SCIENTIFIC INTELLIGENCE</div>
          </div>
        </div>

        <nav className="sidebar-nav" aria-label="Workspace navigation">
          <button
            type="button"
            className={`sidebar-item ${view === "verify" ? "active" : ""}`}
            onClick={() => setView("verify")}
          >
            Verification Workspace
          </button>
          <button
            type="button"
            className={`sidebar-item ${view === "history" ? "active" : ""}`}
            onClick={() => setView("history")}
          >
            Verification History
          </button>
        </nav>

        <div className="sidebar-section">
          <div className="eyebrow">SYSTEM STATUS</div>
          <div className="status-row">
            <span className={`status-dot ${health ? "online" : "offline"}`} />
            API {health ? "Connected" : "Disconnected"}
          </div>
          <div className="status-row">
            <span className={`status-dot ${ready ? "online" : "idle"}`} />
            Model {ready ? "Ready" : "Not loaded"}
          </div>
        </div>

        <div className="sidebar-section">
          <div className="eyebrow">MODEL REGISTRY</div>
          <strong>ScientificClaimVerifier</strong>
          <p>MLflow · Version {modelVersion}</p>
          <div className="tag">Scientific NLI</div>
          <div className="tag">LangGraph</div>
        </div>

        <div className="sidebar-section">
          <div className="eyebrow">KNOWLEDGE BASE</div>
          <strong>SciFact Research Corpus</strong>
          <p>{claims.length} demonstration claims</p>
          <p>Hybrid retrieval + reranking</p>
        </div>

        <div className="sidebar-bottom">
          Evidence-grounded research assistance.
          Predictions are not scientific consensus.
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <span>RESEARCH INTELLIGENCE PLATFORM</span>
          <span className="version-tag">MLFLOW · V{modelVersion}</span>
        </header>

        <div className="hero">
          <div className="hero-chip">EVIDENCE-DRIVEN SCIENTIFIC AI</div>
          <h1>
            Scientific verification,<br />
            <span>grounded in evidence.</span>
          </h1>
          <p>
            Investigate scientific claims with hybrid retrieval,
            passage reranking and domain-specific natural language inference.
            Explore the research behind every assessment.
          </p>
        </div>

        {view === "history" ? (
          <HistoryPanel onOpen={(record) => {
            setResult(record.result);
            setSubmittedClaim(record.claim);
            setSavedRecordId(record.id);
            setTab("evidence");
            setView("verify");
          }} />
        ) : (
          <div>
            <section className="panel input-panel">
          <div className="section-title">
            <h2>Verify a scientific claim</h2>
            <span>01 / RESEARCH INPUT</span>
          </div>

          <div className="mode-switch">
            <button
              type="button"
              className={mode === "dataset" ? "selected" : ""}
              onClick={() => setMode("dataset")}
            >
              SciFact Dataset
            </button>
            <button
              type="button"
              className={mode === "custom" ? "selected" : ""}
              onClick={() => setMode("custom")}
            >
              Custom Claim
            </button>
          </div>

          <form onSubmit={verify}>
            {mode === "dataset" ? (
              <>
                <label>SEARCH SCIENTIFIC CLAIMS</label>
                <input
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="Search by keyword or claim ID..."
                />
                <select
                  value={filteredClaims.some((x) => String(x.id) === selectedId) ? selectedId : ""}
                  onChange={(event) => setSelectedId(event.target.value)}
                  size={1}
                >
                  {!filteredClaims.some((x) => String(x.id) === selectedId) && (
                    <option value="" disabled>Select a matching claim</option>
                  )}
                  {filteredClaims.map((entry) => (
                    <option key={entry.id} value={entry.id}>
                      #{entry.id} — {entry.claim}
                    </option>
                  ))}
                </select>
                <p className="helper">
                  {filteredClaims.length} matching claims ·
                  {selectedClaim ? ` Selected SciFact ID ${selectedClaim.id}` : " No claim selected"}
                </p>
              </>
            ) : (
              <>
                <label>ENTER A SCIENTIFIC CLAIM</label>
                <textarea
                  rows={4}
                  maxLength={2000}
                  placeholder="Example: A scientific claim to verify against the indexed research corpus..."
                  value={customClaim}
                  onChange={(event) => setCustomClaim(event.target.value)}
                />
                <p className="helper">
                  Custom claims are supported, but evidence coverage is limited to our indexed corpus.
                </p>
              </>
            )}

            <div className="form-footer">
              <div className="helper">Retrieval → Reranking → Scientific NLI</div>
              <button className="verify-button" disabled={working || !claim}>
                {working ? "Verifying claim..." : "✦ Verify Claim"}
              </button>
            </div>
          </form>
        </section>

        {error && <div className="error-message">{error}</div>}

        {working && (
          <div className="loading-message">
            <span className="spinner" />
            Evaluating research evidence. First-time model loading can take longer.
          </div>
        )}

        <div className="section-title pipeline-heading">
          <h2>Verification pipeline</h2>
          <span>WORKFLOW OVERVIEW</span>
        </div>
        <div className="pipeline">
          {STEPS.map(([number, title, description]) => (
            <div className="pipeline-step" key={number}>
              <div className="step-number">{number}</div>
              <strong>{title}</strong>
              <small>{description}</small>
            </div>
          ))}
        </div>
        <p className="helper pipeline-note">
          This illustrates the verification workflow. It does not represent
          live per-agent execution progress.
        </p>

        {result && (
          <div className="results">
            <div className="section-title">
              <h2>Verification outcome</h2>
              <span>MODEL ASSESSMENT</span>
            </div>

            {savedRecordId && (
              <div className="notice-saved">
                Viewing saved verification: {savedRecordId}
              </div>
            )}

            <div className={`verdict-card ${verdictStyle}`}>
              <div className="eyebrow">SCIENTIFIC VERDICT · {verdict || "UNKNOWN"}</div>
              <h2>
                {isSupport
                  ? "Evidence supports the claim"
                  : isContradict
                  ? "Evidence contradicts the claim"
                  : "Insufficient or uncertain evidence"}
              </h2>
              <p>Generated from the evidence retrieved by the scientific verifier.</p>
            </div>

            <div className="analyzed-claim">
              <div className="eyebrow">CLAIM ANALYZED</div>
              <p>{submittedClaim}</p>
            </div>

            <div className="result-metrics">
              <div>
                <span>VOTE AGREEMENT</span>
                <strong>{Number.isFinite(confidence) ? confidence.toFixed(2) : "—"}</strong>
              </div>
              <div>
                <span>EVIDENCE SENTENCES</span>
                <strong>{evidence.length}</strong>
              </div>
              <div>
                <span>RETRIEVED PAPERS</span>
                <strong>{paperIds.length}</strong>
              </div>
              <div>
                <span>API LATENCY</span>
                <strong>{Number.isFinite(duration) ? duration.toFixed(1) + "s" : "—"}</strong>
              </div>
            </div>

            <p className="helper">
              Vote agreement is not a calibrated probability that the verdict is correct.
            </p>

            <div className="tabs">
              <button className={tab === "evidence" ? "current" : ""}
                onClick={() => setTab("evidence")}>
                Research Evidence
              </button>
              <button className={tab === "retrieval" ? "current" : ""}
                onClick={() => setTab("retrieval")}>
                Retrieval Inspection
              </button>
              <button className={tab === "technical" ? "current" : ""}
                onClick={() => setTab("technical")}>
                Technical Report
              </button>
            </div>

            {tab === "evidence" && (
              <div className="evidence-list">
                {evidence.length === 0 && (
                  <div className="panel">No evidence sentences returned.</div>
                )}
                {evidence.map((entry, index) => (
                  <article className="evidence-card" key={index}>
                    <div className="evidence-header">
                      <span>EVIDENCE {String(index + 1).padStart(2, "0")}</span>
                      <span>
                        RERANK SCORE · {
                          Number.isFinite(Number(entry.score))
                            ? Number(entry.score).toFixed(3)
                            : "—"
                        }
                      </span>
                    </div>
                    <h3>{entry.title || "Scientific evidence"}</h3>
                    <p>{asText(entry.text ?? entry.sentence ?? entry.content)}</p>
                    <div className="evidence-bottom">
                      <span>
                        Paper {entry.doc_id ?? "—"} ·
                        Sentence {entry.sentence_id ?? "—"}
                      </span>
                      {entry.title && (
                        <a
                          href={`https://scholar.google.com/scholar?q=${encodeURIComponent(entry.title)}`}
                          target="_blank"
                          rel="noreferrer"
                        >
                          Find publication ↗
                        </a>
                      )}
                    </div>
                  </article>
                ))}
              </div>
            )}

            {tab === "retrieval" && (
              <div className="panel">
                <h3>Retrieved paper identifiers</h3>
                <p className="helper">
                  Papers identified by the retrieval stage.
                </p>
                <div className="paper-tags">
                  {paperIds.map((paperId, index) => (
                    <div key={index}>{index + 1}. {asText(paperId)}</div>
                  ))}
                </div>
                <h3>Selected evidence ranking</h3>
                {evidence.map((entry, index) => (
                  <div className="ranking-row" key={index}>
                    <span>
                      Paper {entry.doc_id ?? "—"} ·
                      Sentence {entry.sentence_id ?? "—"}
                    </span>
                    <strong>
                      {Number.isFinite(Number(entry.score))
                        ? Number(entry.score).toFixed(3)
                        : "—"}
                    </strong>
                  </div>
                ))}
              </div>
            )}

            {tab === "technical" && (
              <div className="panel">
                <h3>Technical verification report</h3>
                <p className="report-text">
                  {typeof result.report === "string"
                    ? result.report
                    : asText(result.report?.explanation ?? result.report?.summary
                      ?? "See the full structured response below.")}
                </p>
                <details>
                  <summary>View complete API response</summary>
                  <pre>{JSON.stringify(result, null, 2)}</pre>
                </details>
              </div>
            )}

            <button className="download-button" onClick={downloadResult}>
              ↓ Download Verification Report
            </button>
          </div>
        )}

          </div>
        )}

        <footer>
          VERISCI · SCIENTIFIC CLAIM VERIFICATION · MLflow + FastAPI + LangGraph
        </footer>
      </main>
    </div>
  );
}

export default App;
