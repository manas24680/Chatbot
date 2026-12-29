import { useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  Loader2,
  MessageSquare,
  Plus,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api } from "../api/client";

export default function Sidebar({
  sessions,
  activeSessionId,
  onSelectSession,
  onNewChat,
  onDeleteSession,
  documents,
  onDocumentsChange,
  useRag,
  onToggleRag,
  mobileOpen,
  onCloseMobile,
}) {
  const fileInputRef = useRef(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");

  async function handleFileSelect(e) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    setUploadError("");
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".pdf") && !lower.endsWith(".txt")) {
      setUploadError("Only .pdf and .txt files are allowed.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setUploadError("File exceeds the 10 MB limit.");
      return;
    }

    setUploading(true);
    try {
      await api.uploadDocument(file);
      await onDocumentsChange();
      onToggleRag?.(true);
    } catch (err) {
      setUploadError(err.message || "Failed to index document.");
    } finally {
      setUploading(false);
    }
  }

  return (
    <aside className={`sidebar ${mobileOpen ? "open" : ""}`}>
      <div className="sidebar-top">
        <button
          type="button"
          className="btn-primary new-chat-btn"
          onClick={() => {
            onNewChat();
            onCloseMobile?.();
          }}
        >
          <Plus size={16} />
          <span>New Chat</span>
        </button>
        <button
          type="button"
          className="icon-btn mobile-close-btn"
          onClick={onCloseMobile}
          aria-label="Close sidebar"
        >
          <X size={18} />
        </button>
      </div>

      {/* Chat Sessions */}
      <section className="sidebar-section sessions-section">
        <div className="section-header">
          <MessageSquare size={14} />
          <span>Conversations</span>
          <span className="count-pill">{sessions.length}</span>
        </div>

        <div className="scroll-list">
          {sessions.length === 0 ? (
            <p className="empty-hint">No conversations yet. Start asking a question.</p>
          ) : (
            sessions.map((session) => (
              <div
                key={session.id}
                className={`session-item ${session.id === activeSessionId ? "active" : ""}`}
                onClick={() => {
                  onSelectSession(session.id);
                  onCloseMobile?.();
                }}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelectSession(session.id);
                    onCloseMobile?.();
                  }
                }}
              >
                <span className="session-title" title={session.title}>
                  {session.title}
                </span>
                <button
                  type="button"
                  className="icon-btn danger-hover delete-mini"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteSession(session.id);
                  }}
                  aria-label={`Delete session ${session.title}`}
                  title="Delete conversation"
                >
                  <Trash2 size={14} />
                </button>
              </div>
            ))
          )}
        </div>
      </section>

      {/* Knowledge Base */}
      <section className="sidebar-section kb-section">
        <div className="section-header">
          <BookOpen size={14} />
          <span>Knowledge Base</span>
          <span className="count-pill">{documents.length}</span>
        </div>

        <label className="rag-toggle-row">
          <div>
            <span className="rag-toggle-label">Use RAG Grounding</span>
            <span className="rag-toggle-sub">
              {documents.length === 0
                ? "Upload a PDF/TXT to enable"
                : useRag
                ? "Answers grounded in docs"
                : "General assistant mode"}
            </span>
          </div>
          <input
            type="checkbox"
            className="toggle-input"
            checked={useRag}
            onChange={(e) => onToggleRag(e.target.checked)}
          />
          <span className={`toggle-track ${useRag ? "on" : ""}`}>
            <span className="toggle-thumb" />
          </span>
        </label>

        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.txt"
          hidden
          onChange={handleFileSelect}
        />
        <button
          type="button"
          className="btn-secondary upload-btn"
          onClick={() => fileInputRef.current?.click()}
          disabled={uploading}
        >
          {uploading ? (
            <>
              <Loader2 size={15} className="spin" />
              <span>Indexing document...</span>
            </>
          ) : (
            <>
              <Upload size={15} />
              <span>Upload PDF or TXT</span>
            </>
          )}
        </button>

        {uploadError && (
          <div className="alert-error compact" role="alert">
            <AlertCircle size={14} />
            <span>{uploadError}</span>
          </div>
        )}

        <p className="empty-hint kb-note">
          {documents.length === 0
            ? "Use + in the chat bar (or button above) to upload PDF/TXT files."
            : `${documents.length} file${documents.length > 1 ? "s" : ""} attached above the chat bar.`}
        </p>
      </section>
    </aside>
  );
}
