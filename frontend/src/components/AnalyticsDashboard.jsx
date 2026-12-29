import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  Clock,
  Cpu,
  MessageSquare,
  RefreshCw,
} from "lucide-react";
import { api } from "../api/client";

function formatMs(ms) {
  if (!ms) return "0 ms";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}

function formatTimestamp(iso) {
  try {
    const normalized =
      typeof iso === "string" && !/(?:[Zz]|[+-]\d{2}:\d{2})$/.test(iso)
        ? `${iso}Z`
        : iso;
    const d = new Date(normalized);
    return d.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export default function AnalyticsDashboard() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const fetchAnalytics = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.getAnalytics();
      setData(res);
    } catch (err) {
      setError(err.message || "Failed to load analytics.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchAnalytics();
  }, [fetchAnalytics]);

  return (
    <div className="analytics-page">
      <div className="analytics-header">
        <div>
          <h2>Analytics &amp; Observability Logs</h2>
          <p className="muted">
            SQL-aggregated query telemetry and latency breakdown
          </p>
        </div>
        <button
          type="button"
          className="btn-secondary refresh-btn"
          onClick={fetchAnalytics}
          disabled={loading}
        >
          <RefreshCw size={15} className={loading ? "spin" : ""} />
          <span>Refresh</span>
        </button>
      </div>

      {error && (
        <div className="alert-error" role="alert">
          <AlertCircle size={15} />
          <span>{error}</span>
        </div>
      )}

      {/* 4 KPI Cards */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-top">
            <span>Total Queries</span>
            <MessageSquare size={16} className="kpi-icon indigo" />
          </div>
          <div className="kpi-value">{data ? data.total_queries : "—"}</div>
          <div className="kpi-sub">
            {data
              ? `${data.rag_queries} RAG · ${data.general_queries} General`
              : "Loading..."}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>Avg Total Latency</span>
            <Clock size={16} className="kpi-icon sky" />
          </div>
          <div className="kpi-value">
            {data ? formatMs(data.avg_total_latency_ms) : "—"}
          </div>
          <div className="kpi-sub">End-to-end successful calls</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>Avg RAG vs LLM Latency</span>
            <Cpu size={16} className="kpi-icon amber" />
          </div>
          <div className="kpi-value kpi-split">
            {data
              ? `${Math.round(data.avg_retrieval_ms)}ms / ${Math.round(data.avg_llm_ms)}ms`
              : "—"}
          </div>
          <div className="kpi-sub">Vector retrieval / generation</div>
        </div>
      </div>

      {/* Recent Logs Table */}
      <div className="logs-card">
        <div className="logs-card-header">
          <h3>Recent Query &amp; Latency Logs</h3>
          <span className="count-pill">{data?.recent_logs?.length ?? 0} latest</span>
        </div>

        <div className="table-scroll">
          <table className="logs-table">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Mode</th>
                <th>Query / Event</th>
                <th>Latency (RAG / LLM / Total)</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {!data || data.recent_logs.length === 0 ? (
                <tr>
                  <td colSpan={5} className="table-empty">
                    {loading
                      ? "Loading telemetry..."
                      : "No query logs recorded yet. Send a chat message to populate metrics."}
                  </td>
                </tr>
              ) : (
                data.recent_logs.map((row, idx) => (
                  <tr key={`${row.query_log_id ?? "err"}-${idx}`}>
                    <td className="mono nowrap">{formatTimestamp(row.created_at)}</td>
                    <td>
                      <span
                        className={`mode-chip ${
                          row.mode === "rag"
                            ? "rag"
                            : row.mode === "error"
                            ? "error"
                            : "general"
                        }`}
                      >
                        {row.mode.toUpperCase()}
                      </span>
                    </td>
                    <td className="query-cell" title={row.query_preview}>
                      {row.query_preview}
                    </td>
                    <td className="mono nowrap">
                      {Math.round(row.retrieval_ms)}ms / {Math.round(row.llm_ms)}ms /{" "}
                      <strong>{formatMs(row.total_latency_ms)}</strong>
                    </td>
                    <td>
                      <span
                        className={`status-badge ${
                          row.status_code === 200 ? "ok" : "fail"
                        }`}
                      >
                        {row.status_code}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
