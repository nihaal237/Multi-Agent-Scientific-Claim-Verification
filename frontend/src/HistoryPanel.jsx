import { useEffect, useState } from "react";

export default function HistoryPanel({ onOpen }) {
  const [records, setRecords] = useState([]);
  const [filter, setFilter] = useState("ALL");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function refresh() {
    setLoading(true);
    setError("");
    try {
      const response = await fetch("/api/history?limit=100", {
        cache: "no-store",
      });

      if (!response.ok) {
        throw new Error(
          response.status === 404
            ? "History is disabled on this server."
            : `History API returned HTTP ${response.status}`
        );
      }

      const data = await response.json();
      if (!Array.isArray(data)) throw new Error("Invalid history response");
      setRecords(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refresh();
  }, []);

  async function openRecord(id) {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(
        `/api/history/${encodeURIComponent(id)}`,
        { cache: "no-store" }
      );

      if (!response.ok) {
        throw new Error(`Cannot retrieve record: HTTP ${response.status}`);
      }

      const record = await response.json();

      if (!record.result || typeof record.result !== "object") {
        throw new Error("Saved verification result is missing.");
      }

      onOpen(record);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const filtered = records.filter((record) => {
    const verdict = String(record.verdict).toUpperCase();
    if (filter === "ALL") return true;
    if (filter === "NEI") {
      return ["NEI", "NOT ENOUGH INFO", "INSUFFICIENT_EVIDENCE"]
        .includes(verdict);
    }
    return verdict === filter;
  });

  return (
    <section className="panel history-panel">
      <div className="section-title">
        <h2>Verification History</h2>
        <span>POSTGRESQL RECORDS</span>
      </div>

      <p className="helper">
        Previously verified scientific claims. Opening a saved result
        does not rerun the MLflow model.
      </p>

      <div className="history-toolbar">
        <select
          aria-label="Filter by verdict"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
        >
          <option value="ALL">All verdicts</option>
          <option value="SUPPORT">Support</option>
          <option value="CONTRADICT">Contradict</option>
          <option value="NEI">Insufficient evidence</option>
        </select>

        <button type="button" onClick={refresh} disabled={loading}>
          {loading ? "Loading..." : "Refresh"}
        </button>
      </div>

      {error && <div className="error-message">{error}</div>}

      {!loading && !error && records.length === 0 && (
        <div className="history-empty">No saved verifications yet.</div>
      )}

      <div className="history-list">
        {filtered.map((record) => (
          <article className="history-record" key={record.id}>
            <div className="history-record-top">
              <span className={`history-verdict ${String(record.verdict).toLowerCase()}`}>
                {record.verdict}
              </span>
              <span className="helper">
                {new Date(record.created_at).toLocaleString()}
              </span>
            </div>

            <p>{record.claim}</p>

            <div className="history-record-bottom">
              <span>
                Model v{record.model_version} ·
                Vote agreement: {
                  record.confidence == null
                    ? "N/A"
                    : Number(record.confidence).toFixed(2)
                }
              </span>
              <button
                type="button"
                disabled={loading}
                onClick={() => openRecord(record.id)}
              >
                View saved result
              </button>
            </div>
          </article>
        ))}
      </div>

      {records.length >= 100 && (
        <p className="helper">Showing the latest 100 saved verifications.</p>
      )}
    </section>
  );
}
