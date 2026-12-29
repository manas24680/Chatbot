import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  AlertCircle,
  Bot,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  FileText,
  Loader2,
  MessageSquareDot,
  Plus,
  Send,
  User,
  X,
} from "lucide-react";

const GREETING_TEMPLATES = [
  (name) => `Hi ${name}! How is your day going?`,
  (name) => `Hey ${name}, good to see you!`,
  (name) => `Hello ${name}! What's on your mind?`,
  (name) => `Welcome back, ${name}!`,
  (name) => `Hey there, ${name}! How are things going?`,
  (name) => `Hi ${name}! Ready whenever you are.`,
];

function getDisplayName(userName) {
  const clean = (userName || "").trim();
  return clean || "there";
}

function formatLatencyPill(latency) {
  if (!latency) return null;
  const totalSec = (latency.total_latency_ms / 1000).toFixed(2);
  const ragMs = Math.round(latency.retrieval_ms || 0);
  const llmSec = ((latency.llm_ms || 0) / 1000).toFixed(2);
  return `Total: ${totalSec}s | RAG: ${ragMs}ms | LLM: ${llmSec}s`;
}

function SourcesDrawer({ sources }) {
  const [open, setOpen] = useState(false);
  if (!sources || sources.length === 0) return null;

  return (
    <div className="sources-box">
      <button
        type="button"
        className="sources-toggle"
        onClick={() => setOpen((prev) => !prev)}
      >
        {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        <FileText size={13} />
        <span>Sources Used ({sources.length})</span>
      </button>

      {open && (
        <div className="sources-list">
          {sources.map((src, idx) => (
            <div key={`${src.document_name}-${src.page}-${idx}`} className="source-card">
              <div className="source-card-header">
                <span className="source-filename">
                  {src.document_name} · Page {src.page}
                </span>
                <span className="score-badge">
                  {Math.round((src.score || 0) * 100)}% match
                </span>
              </div>
              <p className="source-excerpt">{src.excerpt}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function ChatWindow({
  userName,
  messages,
  loadingMessages,
  sending,
  pendingQuery = "",
  error,
  ragActive,
  documents = [],
  focusTrigger = 0,
  isModalOpen = false,
  onSendMessage,
  onUploadDocument,
  onDeleteDocument,
}) {
  const [input, setInput] = useState("");
  const [uploading, setUploading] = useState(false);
  const [deletingDocId, setDeletingDocId] = useState(null);
  const [uploadNotice, setUploadNotice] = useState("");
  const [uploadError, setUploadError] = useState("");
  const endRef = useRef(null);
  const fileInputRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    if (isModalOpen || sending) return;
    const id = requestAnimationFrame(() => {
      textareaRef.current?.focus();
    });
    return () => cancelAnimationFrame(id);
  }, [focusTrigger, isModalOpen, sending]);

  useEffect(() => {
    function focusInput() {
      if (!isModalOpen && document.visibilityState === "visible") {
        textareaRef.current?.focus();
      }
    }
    window.addEventListener("focus", focusInput);
    document.addEventListener("visibilitychange", focusInput);
    return () => {
      window.removeEventListener("focus", focusInput);
      document.removeEventListener("visibilitychange", focusInput);
    };
  }, [isModalOpen]);

  const greetingText = useMemo(() => {
    const name = getDisplayName(userName);
    const pick = GREETING_TEMPLATES[Math.floor(Math.random() * GREETING_TEMPLATES.length)];
    return pick(name);
  }, [userName, messages.length === 0]);

  async function handleRemoveDoc(docId) {
    if (!onDeleteDocument) return;
    setUploadError("");
    setUploadNotice("");
    setDeletingDocId(docId);
    try {
      await onDeleteDocument(docId);
    } catch (err) {
      setUploadError(err.message || "Failed to remove document.");
    } finally {
      setDeletingDocId(null);
    }
  }

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  async function handleFileSelect(e) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || !onUploadDocument) return;

    setUploadError("");
    setUploadNotice("");

    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".pdf") && !lower.endsWith(".txt")) {
      setUploadError("Only .pdf and .txt files are supported.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setUploadError("File exceeds the 10 MB limit.");
      return;
    }

    setUploading(true);
    try {
      const doc = await onUploadDocument(file);
      setUploadNotice(
        `Indexed "${doc?.filename || file.name}"${
          doc?.chunk_count ? ` (${doc.chunk_count} chunks)` : ""
        }. RAG is now ready.`
      );
      setTimeout(() => setUploadNotice(""), 4500);
    } catch (err) {
      setUploadError(err.message || "Failed to upload document.");
    } finally {
      setUploading(false);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || sending) return;
    setInput("");
    onSendMessage(trimmed);
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  }

  return (
    <div className="chat-container">
      <div className="chat-scroll">
        {loadingMessages ? (
          <div className="chat-loading-state">
            <Loader2 size={22} className="spin" />
            <span>Loading conversation...</span>
          </div>
        ) : messages.length === 0 && !sending ? (
          <div className="empty-chat">
            <div className="empty-chat-icon">
              <MessageSquareDot size={26} />
            </div>
            <h2>{greetingText}</h2>
          </div>
        ) : (
          <div className="message-list">
            {messages.map((msg) => (
              <div key={msg.query_log_id} className="turn-group">
                {/* User Message */}
                <div className="msg-row user">
                  <div className="msg-avatar user-avatar">
                    <User size={15} />
                  </div>
                  <div className="msg-bubble user-bubble">{msg.user_query}</div>
                </div>

                {/* Assistant Message */}
                <div className="msg-row assistant">
                  <div className="msg-avatar bot-avatar">
                    <Bot size={15} />
                  </div>
                  <div className="assistant-col">
                    <div className="msg-bubble bot-bubble markdown-body">
                      <ReactMarkdown>{msg.bot_response}</ReactMarkdown>
                    </div>

                    <div className="msg-meta-row">
                      <span
                        className={`mode-chip ${msg.mode === "rag" ? "rag" : "general"}`}
                      >
                        {msg.mode === "rag" ? "RAG" : "General"}
                      </span>

                      {msg.latency && (
                        <span className="latency-pill">
                          <Clock size={12} />
                          {formatLatencyPill(msg.latency)}
                        </span>
                      )}

                      {msg.latency?.prompt_tokens != null &&
                        msg.latency?.response_tokens != null && (
                          <span className="token-pill">
                            {msg.latency.prompt_tokens + msg.latency.response_tokens} tok
                          </span>
                        )}
                    </div>

                    <SourcesDrawer sources={msg.sources} />
                  </div>
                </div>
              </div>
            ))}

            {sending && (
              <div className="turn-group">
                {pendingQuery && (
                  <div className="msg-row user">
                    <div className="msg-avatar user-avatar">
                      <User size={15} />
                    </div>
                    <div className="msg-bubble user-bubble">{pendingQuery}</div>
                  </div>
                )}
                <div className="msg-row assistant">
                  <div className="msg-avatar bot-avatar">
                    <Bot size={15} />
                  </div>
                  <div className="msg-bubble bot-bubble typing-bubble">
                    <span className="dot" />
                    <span className="dot" />
                    <span className="dot" />
                    <span className="typing-label">Thinking...</span>
                  </div>
                </div>
              </div>
            )}

            <div ref={endRef} />
          </div>
        )}
      </div>

      {uploadNotice && (
        <div className="chat-success-banner" role="status">
          <Check size={15} />
          <span>{uploadNotice}</span>
        </div>
      )}

      {(error || uploadError) && (
        <div className="chat-error-banner" role="alert">
          <AlertCircle size={15} />
          <span>{uploadError || error}</span>
        </div>
      )}

      {documents.length > 0 && (
        <div className="composer-docs-bar" aria-label="Attached documents">
          {documents.map((doc) => (
            <div key={doc.id} className="composer-doc-chip">
              <FileText size={13} className="chip-icon" />
              <span className="chip-name" title={doc.filename}>
                {doc.filename}
              </span>
              <span className="chip-chunks" title={`${doc.chunk_count} indexed chunks`}>
                {doc.chunk_count}c
              </span>
              <button
                type="button"
                className="chip-remove-btn"
                onClick={() => handleRemoveDoc(doc.id)}
                disabled={deletingDocId === doc.id}
                aria-label={`Remove ${doc.filename}`}
                title={`Remove ${doc.filename}`}
              >
                {deletingDocId === doc.id ? (
                  <Loader2 size={12} className="spin" />
                ) : (
                  <X size={13} />
                )}
              </button>
            </div>
          ))}
        </div>
      )}

      <form className="composer" onSubmit={handleSubmit}>
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.txt"
          hidden
          onChange={handleFileSelect}
        />
        <button
          type="button"
          className="attach-btn"
          onClick={() => fileInputRef.current?.click()}
          disabled={uploading}
          aria-label="Upload PDF or TXT document"
          title="Upload PDF or TXT to Knowledge Base"
        >
          {uploading ? <Loader2 size={17} className="spin" /> : <Plus size={18} />}
        </button>

        <textarea
          ref={textareaRef}
          rows={1}
          placeholder="Message..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={sending}
        />
        <button
          type="submit"
          className="btn-primary send-btn"
          disabled={sending || !input.trim()}
          aria-label="Send message"
        >
          {sending ? <Loader2 size={16} className="spin" /> : <Send size={16} />}
        </button>
      </form>
    </div>
  );
}
