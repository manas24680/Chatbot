import { useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  Check,
  FileText,
  Loader2,
  LogIn,
  MessageSquare,
  Paperclip,
  Pencil,
  Plus,
  Search,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api } from "../api/client";

export default function Sidebar({
  isGuest = false,
  onPromptSignIn,
  sessions,
  activeSessionId,
  onSelectSession,
  onNewChat,
  onRenameSession,
  onDeleteSession,
  documents,
  attachedCount = 0,
  attachedDocIds = [],
  onDocumentsChange,
  onDocumentUploaded,
  onAttachDocument,
  onDetachDocument,
  onDeleteDocument,
  useRag,
  onToggleRag,
  mobileOpen,
  onCloseMobile,
}) {
  const fileInputRef = useRef(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [editingSessionId, setEditingSessionId] = useState(null);
  const [titleDraft, setTitleDraft] = useState("");
  const [renaming, setRenaming] = useState(false);
  const [deletingDocId, setDeletingDocId] = useState(null);
  const [sessionSearch, setSessionSearch] = useState("");

  const filteredSessions = (() => {
    const q = sessionSearch.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter((s) => (s.title || "").toLowerCase().includes(q));
  })();

  async function commitRename(sessionId) {
    const trimmed = titleDraft.trim();
    if (!trimmed) {
      setEditingSessionId(null);
      return;
    }
    setRenaming(true);
    try {
      await onRenameSession?.(sessionId, trimmed);
    } finally {
      setRenaming(false);
      setEditingSessionId(null);
    }
  }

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
      const uploaded = await api.uploadDocument(file);
      await onDocumentsChange();
      onDocumentUploaded?.(uploaded);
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

      {/* Guest Mode Notice or Chat Sessions */}
      {isGuest ? (
        <section className="sidebar-section guest-sidebar-box">
          <p className="guest-sidebar-title">Guest Mode</p>
          <p className="guest-sidebar-text">
            You can upload up to <strong>2 temporary files</strong>. Your chats and
            files won&apos;t be saved — sign in to save history and upload more.
          </p>
          <button
            type="button"
            className="btn-primary guest-signin-btn"
            onClick={() => {
              onCloseMobile?.();
              onPromptSignIn?.();
            }}
          >
            <LogIn size={15} />
            <span>Sign In to Save</span>
          </button>
        </section>
      ) : (
        <>
          <section className="sidebar-section sessions-section">
        <div className="section-header">
          <MessageSquare size={14} />
          <span>Conversations</span>
          <span className="count-pill">{filteredSessions.length}</span>
        </div>

        {sessions.length > 0 && (
          <div className="session-search-wrap">
            <Search size={13} className="session-search-icon" />
            <input
              type="text"
              className="session-search-input"
              placeholder="Search conversations..."
              value={sessionSearch}
              onChange={(e) => setSessionSearch(e.target.value)}
              aria-label="Filter conversations by title"
            />
            {sessionSearch && (
              <button
                type="button"
                className="icon-btn session-search-clear"
                onClick={() => setSessionSearch("")}
                aria-label="Clear search"
              >
                <X size={12} />
              </button>
            )}
          </div>
        )}

        <div className="scroll-list">
          {sessions.length === 0 ? (
            <p className="empty-hint">No conversations yet. Start asking a question.</p>
          ) : filteredSessions.length === 0 ? (
            <p className="empty-hint">No matching conversations.</p>
          ) : (
            filteredSessions.map((session) => {
              const isEditing = editingSessionId === session.id;
              return (
                <div
                  key={session.id}
                  className={`session-item ${session.id === activeSessionId ? "active" : ""}`}
                  onClick={() => {
                    if (isEditing) return;
                    onSelectSession(session.id);
                    onCloseMobile?.();
                  }}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (isEditing) return;
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelectSession(session.id);
                      onCloseMobile?.();
                    }
                  }}
                >
                  {isEditing ? (
                    <div
                      className="session-rename-row"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <input
                        type="text"
                        className="session-rename-input"
                        value={titleDraft}
                        onChange={(e) => setTitleDraft(e.target.value)}
                        maxLength={200}
                        autoFocus
                        disabled={renaming}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            commitRename(session.id);
                          } else if (e.key === "Escape") {
                            setEditingSessionId(null);
                          }
                        }}
                      />
                      <button
                        type="button"
                        className="icon-btn"
                        onClick={() => commitRename(session.id)}
                        disabled={renaming}
                        aria-label="Save title"
                        title="Save title"
                      >
                        <Check size={13} />
                      </button>
                      <button
                        type="button"
                        className="icon-btn"
                        onClick={() => setEditingSessionId(null)}
                        disabled={renaming}
                        aria-label="Cancel rename"
                        title="Cancel"
                      >
                        <X size={13} />
                      </button>
                    </div>
                  ) : (
                    <>
                      <span className="session-title" title={session.title}>
                        {session.title}
                      </span>
                      <div className="session-actions">
                        <button
                          type="button"
                          className="icon-btn delete-mini"
                          onClick={(e) => {
                            e.stopPropagation();
                            setTitleDraft(session.title);
                            setEditingSessionId(session.id);
                          }}
                          aria-label={`Rename session ${session.title}`}
                          title="Rename conversation"
                        >
                          <Pencil size={13} />
                        </button>
                        <button
                          type="button"
                          className="icon-btn danger-hover delete-mini"
                          onClick={(e) => {
                            e.stopPropagation();
                            const r = e.currentTarget.getBoundingClientRect();
                            onDeleteSession(session.id, {
                              top: r.top,
                              right: r.right,
                              bottom: r.bottom,
                              left: r.left,
                            });
                          }}
                          aria-label={`Delete session ${session.title}`}
                          title="Delete conversation"
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </>
                  )}
                </div>
              );
            })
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

        {documents.length === 0 ? (
          <p className="empty-hint kb-note">
            Use + in the chat bar (or button above) to attach a PDF/TXT file.
          </p>
        ) : (
          <div className="scroll-list doc-list">
            {documents.map((doc) => {
              const isAttached = attachedDocIds.includes(doc.id);
              const isDeleting = deletingDocId === doc.id;
              return (
                <div key={doc.id} className="doc-item">
                  <FileText size={14} className="doc-icon" />
                  <div className="doc-meta">
                    <span className="doc-name" title={doc.filename}>
                      {doc.filename}
                    </span>
                    <span className="doc-sub">
                      {doc.chunk_count} chunk{doc.chunk_count === 1 ? "" : "s"}
                      {isAttached ? " · Attached" : ""}
                    </span>
                  </div>
                  <div className="session-actions">
                    <button
                      type="button"
                      className="icon-btn delete-mini"
                      onClick={() => {
                        if (isAttached) {
                          onDetachDocument?.(doc.id);
                        } else {
                          onAttachDocument?.(doc);
                          onCloseMobile?.();
                        }
                      }}
                      title={
                        isAttached
                          ? "Remove from next prompt"
                          : "Attach to next prompt"
                      }
                      aria-label={
                        isAttached
                          ? `Detach ${doc.filename}`
                          : `Attach ${doc.filename}`
                      }
                    >
                      {isAttached ? <Check size={13} /> : <Paperclip size={13} />}
                    </button>
                    <button
                      type="button"
                      className="icon-btn danger-hover delete-mini"
                      disabled={isDeleting}
                      onClick={async (e) => {
                        e.stopPropagation();
                        const r = e.currentTarget.getBoundingClientRect();
                        setDeletingDocId(doc.id);
                        setUploadError("");
                        try {
                          await onDeleteDocument?.(doc.id, {
                            top: r.top,
                            right: r.right,
                            bottom: r.bottom,
                            left: r.left,
                          });
                        } catch (err) {
                          setUploadError(err.message || "Failed to delete document.");
                        } finally {
                          setDeletingDocId(null);
                        }
                      }}
                      title="Delete saved file"
                      aria-label={`Delete ${doc.filename}`}
                    >
                      {isDeleting ? (
                        <Loader2 size={13} className="spin" />
                      ) : (
                        <Trash2 size={13} />
                      )}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {attachedCount > 0 && (
          <p className="empty-hint kb-note">
            {attachedCount} file{attachedCount > 1 ? "s" : ""} attached for your next message (auto-clears after sending).
          </p>
        )}
      </section>
        </>
      )}
    </aside>
  );
}
