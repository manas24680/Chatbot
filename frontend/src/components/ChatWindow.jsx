import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  AlertCircle,
  ArrowDown,
  Bot,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  Copy,
  FileText,
  Loader2,
  MessageSquareDot,
  Mic,
  MicOff,
  Pencil,
  Plus,
  RotateCcw,
  Send,
  Square,
  ThumbsDown,
  ThumbsUp,
  Upload,
  User,
  X,
} from "lucide-react";

const GENERAL_STARTER_POOL = [
  "What is REST API?",
  "Explain RAG in simple terms",
  "What is the current date and time?",
  "Give me 3 tips for clean code",
  "How does JWT authentication work?",
  "Suggest a quick 15-minute study plan",
  "What is the difference between SQL and NoSQL?",
  "Tell me a surprising science fact",
  "Write a polite follow-up email template",
  "How do I stay focused while working?",
  "Explain recursion using an everyday example",
  "What makes a good Git commit message?",
  "Compare Python lists and tuples briefly",
  "Give me 3 quick morning habits",
  "What is the difference between HTTP and HTTPS?",
  "Suggest 3 beginner project ideas in Python",
];

const DOC_PROMPT_TEMPLATES = [
  (name) => `Summarize ${name}`,
  (name) => `Explain ${name} in short`,
  (name) => `List key points from ${name}`,
  (name) => `What are the main takeaways in ${name}?`,
  (name) => `Are there any deadlines or dates in ${name}?`,
  (name) => `What important terms are defined in ${name}?`,
  (name) => `Give a bullet-point overview of ${name}`,
  (name) => `Create 3 quick revision questions from ${name}`,
];

function cleanDocLabel(filename) {
  return (filename || "the document")
    .replace(/\.[^.]+$/, "")
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function pickRandom(items, count) {
  const arr = [...items];
  for (let i = arr.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr.slice(0, count);
}

function buildStarterPrompts(documents) {
  if (!documents || documents.length === 0) {
    return pickRandom(GENERAL_STARTER_POOL, 4);
  }
  const candidates = [];
  for (const doc of documents.slice(0, 3)) {
    const label = cleanDocLabel(doc.filename);
    const chosenTemplates = pickRandom(DOC_PROMPT_TEMPLATES, 4);
    for (const tpl of chosenTemplates) {
      candidates.push(tpl(label));
    }
  }
  return pickRandom(candidates, 4);
}

const GREETING_TEMPLATES = [
  (name) => `Hi ${name}! How is your day going?`,
  (name) => `Hey ${name}, good to see you!`,
  (name) => `Hello ${name}! What's on your mind?`,
  (name) => `Welcome back, ${name}!`,
  (name) => `Hey there, ${name}! How are things going?`,
  (name) => `Hi ${name}! Ready whenever you are.`,
];

const BARE_URL_RE = /(?<![(<\[`])(https?:\/\/[^\s<>()\[\]`]+)/g;

function linkifyPlainUrls(text) {
  if (!text || !text.includes("http")) return text;
  // Preserve code blocks and existing markdown links while turning bare URLs into links.
  const parts = text.split(/(```[\s\S]*?```|`[^`]*`|\[[^\]]*\]\([^)]*\))/g);
  return parts
    .map((part, idx) => {
      if (idx % 2 === 1) return part;
      return part.replace(BARE_URL_RE, (url) => {
        const clean = url.replace(/[.,;:!?]+$/, "");
        const trail = url.slice(clean.length);
        return `[${clean}](${clean})${trail}`;
      });
    })
    .join("");
}

function CodeBlock({ children, onCopied }) {
  const preRef = useRef(null);
  const [copied, setCopied] = useState(false);

  async function handleCopyCode() {
    const codeText = preRef.current?.innerText || "";
    try {
      await navigator.clipboard.writeText(codeText);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = codeText;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    setCopied(true);
    onCopied?.("Code copied");
    setTimeout(() => setCopied(false), 1800);
  }

  return (
    <div className="code-block-wrap">
      <button
        type="button"
        className={`code-copy-btn ${copied ? "copied" : ""}`}
        onClick={handleCopyCode}
        title={copied ? "Copied!" : "Copy code"}
        aria-label="Copy code"
      >
        {copied ? <Check size={12} /> : <Copy size={12} />}
      </button>
      <pre ref={preRef}>{children}</pre>
    </div>
  );
}

function buildMarkdownComponents(onCopied) {
  return {
    a({ href, children, ...props }) {
      const safeHref =
        typeof href === "string" && /^https?:\/\//i.test(href.trim()) ? href.trim() : null;
      if (!safeHref) return <span>{children}</span>;
      return (
        <a href={safeHref} target="_blank" rel="noopener noreferrer" {...props}>
          {children}
        </a>
      );
    },
    pre({ children }) {
      return <CodeBlock onCopied={onCopied}>{children}</CodeBlock>;
    },
  };
}

function getUniqueSourceDocs(sources) {
  if (!Array.isArray(sources) || sources.length === 0) return [];
  const seen = new Set();
  const names = [];
  for (const src of sources) {
    const name = src?.document_name;
    if (name && !seen.has(name)) {
      seen.add(name);
      names.push(name);
    }
  }
  return names;
}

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

function CopyButton({ text, onCopied }) {
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(text || "");
      setCopied(true);
      onCopied?.();
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback for restricted clipboard environments
      const ta = document.createElement("textarea");
      ta.value = text || "";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      setCopied(true);
      onCopied?.();
      setTimeout(() => setCopied(false), 1800);
    }
  }

  return (
    <button
      type="button"
      className={`msg-icon-btn copy-msg-btn ${copied ? "copied" : ""}`}
      onClick={handleCopy}
      title={copied ? "Copied!" : "Copy answer"}
      aria-label={copied ? "Copied" : "Copy answer"}
    >
      {copied ? <Check size={13} /> : <Copy size={13} />}
    </button>
  );
}

function MessageActions({
  msg,
  sending,
  onSubmitFeedback,
  onRemoveFeedback,
  onRegenerate,
  onCopied,
}) {
  const canRate = typeof msg.query_log_id === "number" && Boolean(onSubmitFeedback);
  const currentRating = msg.feedback?.rating ?? null;
  const [submitting, setSubmitting] = useState(false);
  const [showCommentBox, setShowCommentBox] = useState(false);
  const [comment, setComment] = useState(msg.feedback?.comment || "");
  const [feedbackError, setFeedbackError] = useState("");

  async function removeRating() {
    if (!canRate || !onRemoveFeedback || submitting) return;
    setSubmitting(true);
    setFeedbackError("");
    try {
      await onRemoveFeedback(msg.query_log_id);
      setShowCommentBox(false);
      setComment("");
    } catch (err) {
      setFeedbackError(err.message || "Failed to remove feedback.");
    } finally {
      setSubmitting(false);
    }
  }

  async function sendRating(rating, commentText = null) {
    if (!canRate || submitting) return;
    setSubmitting(true);
    setFeedbackError("");
    try {
      await onSubmitFeedback(msg.query_log_id, rating, commentText);
      if (rating === 1) {
        setShowCommentBox(false);
        setComment("");
      }
    } catch (err) {
      setFeedbackError(err.message || "Failed to save feedback.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleCommentSubmit(e) {
    e.preventDefault();
    await sendRating(-1, comment.trim() || null);
    setShowCommentBox(false);
  }

  return (
    <div className="msg-actions-wrap">
      <div className="msg-meta-row clean-meta-row">
        {msg.stopped && <span className="token-pill">Stopped</span>}
        <CopyButton text={msg.bot_response} onCopied={onCopied} />
        {onRegenerate && (
          <button
            type="button"
            className="msg-icon-btn"
            onClick={() => onRegenerate(msg)}
            disabled={sending}
            title="Regenerate response"
            aria-label="Regenerate response"
          >
            <RotateCcw size={13} />
          </button>
        )}
        {canRate && (
          <>
            <button
              type="button"
              className={`msg-icon-btn ${currentRating === 1 ? "active-up" : ""}`}
              onClick={() => (currentRating === 1 ? removeRating() : sendRating(1, null))}
              disabled={submitting}
              title={currentRating === 1 ? "Remove thumbs up" : "Helpful"}
              aria-label={currentRating === 1 ? "Remove thumbs up" : "Thumbs up"}
            >
              <ThumbsUp size={13} />
            </button>
            <button
              type="button"
              className={`msg-icon-btn ${currentRating === -1 ? "active-down" : ""}`}
              onClick={() => {
                if (currentRating === -1) {
                  removeRating();
                  return;
                }
                setFeedbackError("");
                setComment(msg.feedback?.comment || "");
                setShowCommentBox(true);
              }}
              disabled={submitting}
              title={currentRating === -1 ? "Remove thumbs down" : "Not helpful"}
              aria-label={currentRating === -1 ? "Remove thumbs down" : "Thumbs down"}
            >
              <ThumbsDown size={13} />
            </button>
          </>
        )}
      </div>

      {showCommentBox && (
        <form className="feedback-comment-box" onSubmit={handleCommentSubmit}>
          <input
            type="text"
            className="feedback-comment-input"
            placeholder="What can we do to meet your expectations?"
            value={comment}
            maxLength={500}
            autoFocus
            onChange={(e) => setComment(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") setShowCommentBox(false);
            }}
          />
          <button
            type="submit"
            className="btn-primary btn-xs"
            disabled={submitting}
          >
            {submitting ? <Loader2 size={12} className="spin" /> : "Send"}
          </button>
          <button
            type="button"
            className="btn-ghost btn-xs"
            disabled={submitting}
            onClick={() => setShowCommentBox(false)}
          >
            Cancel
          </button>
        </form>
      )}

      {feedbackError && (
        <span className="feedback-inline-error" role="alert">
          {feedbackError}
        </span>
      )}
    </div>
  );
}

export default function ChatWindow({
  isGuest = false,
  isGuestLimitReached = false,
  guestDocCount = 0,
  onPromptSignIn,
  onGuestLimitReached,
  userName,
  messages,
  loadingMessages,
  sending,
  queuedMessages = [],
  onRemoveQueuedMessage,
  pendingQuery = "",
  pendingAttachedNames = [],
  streamingAnswer = "",
  streamingMode = null,
  streamingSources = [],
  error,
  ragActive,
  documents = [],
  focusTrigger = 0,
  isModalOpen = false,
  onSendMessage,
  onStopGenerating,
  onUploadDocument,
  onDeleteDocument,
  onSubmitFeedback,
  onRemoveFeedback,
  onRegenerateMessage,
  onEditResendMessage,
  onShowToast,
}) {
  const [input, setInput] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadingFileName, setUploadingFileName] = useState("");
  const [deletingDocId, setDeletingDocId] = useState(null);
  const [uploadNotice, setUploadNotice] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [editingMsgId, setEditingMsgId] = useState(null);
  const [editDraft, setEditDraft] = useState("");
  const [showScrollBottom, setShowScrollBottom] = useState(false);
  const [listening, setListening] = useState(false);
  const recognitionRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);
  const dragDepthRef = useRef(0);
  const scrollContainerRef = useRef(null);
  const shouldAutoScrollRef = useRef(true);
  const prevSendingRef = useRef(false);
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

  const docsKey = documents.map((d) => `${d.id}:${d.filename}`).join("|");
  const isEmptyChat = messages.length === 0;

  const greetingText = useMemo(() => {
    const name = getDisplayName(userName);
    const pick = GREETING_TEMPLATES[Math.floor(Math.random() * GREETING_TEMPLATES.length)];
    return pick(name);
  }, [userName, isEmptyChat, focusTrigger]);

  const starterPrompts = useMemo(() => {
    return buildStarterPrompts(documents);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [docsKey, isEmptyChat, focusTrigger]);

  const markdownComponents = useMemo(
    () => buildMarkdownComponents(onShowToast),
    [onShowToast]
  );

  useEffect(() => {
    return () => {
      if (recognitionRef.current) {
        try {
          recognitionRef.current.stop();
        } catch {
          // ignore
        }
        recognitionRef.current = null;
      }
    };
  }, []);

  function toggleVoiceInput() {
    if (listening && recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // ignore
      }
      return;
    }

    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      onShowToast?.("Voice input isn't supported in this browser");
      return;
    }

    const recognition = new SpeechRec();
    recognition.lang = "en-US";
    recognition.interimResults = false;
    recognition.continuous = false;
    recognitionRef.current = recognition;

    recognition.onstart = () => setListening(true);
    recognition.onresult = (event) => {
      const transcript = Array.from(event.results || [])
        .map((r) => r[0]?.transcript || "")
        .join(" ")
        .trim();
      if (transcript) {
        setInput((prev) => (prev ? `${prev.trim()} ${transcript}` : transcript));
        requestAnimationFrame(() => textareaRef.current?.focus());
      }
    };
    recognition.onerror = (event) => {
      setListening(false);
      if (event.error === "not-allowed") {
        onShowToast?.("Microphone permission denied");
      } else if (event.error && event.error !== "no-speech" && event.error !== "aborted") {
        onShowToast?.("Voice input stopped");
      }
    };
    recognition.onend = () => {
      setListening(false);
      recognitionRef.current = null;
    };

    try {
      recognition.start();
    } catch {
      setListening(false);
    }
  }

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

  function handleChatScroll() {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    shouldAutoScrollRef.current = distanceFromBottom < 80;
    setShowScrollBottom(distanceFromBottom >= 140);
  }

  function handleChatWheel(e) {
    if (e.deltaY < 0) {
      shouldAutoScrollRef.current = false;
    }
  }

  function scrollToBottom() {
    const el = scrollContainerRef.current;
    shouldAutoScrollRef.current = true;
    setShowScrollBottom(false);
    if (el) {
      el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
    }
  }

  useEffect(() => {
    const el = scrollContainerRef.current;
    const justStartedSending = sending && !prevSendingRef.current;
    prevSendingRef.current = sending;

    if (justStartedSending) {
      shouldAutoScrollRef.current = true;
    }

    if (!el || !shouldAutoScrollRef.current) return;

    // Instant jump during active streaming avoids queued smooth-scroll animations
    // fighting the user when they try to scroll up.
    if (sending || streamingAnswer) {
      el.scrollTop = el.scrollHeight;
    } else {
      endRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, sending, streamingAnswer]);

  async function processFile(file) {
    if (!file || !onUploadDocument) return;
    if (isGuest && isGuestLimitReached) {
      setUploadNotice("");
      setUploadError("");
      onGuestLimitReached?.();
      return;
    }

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
    setUploadingFileName(file.name);
    try {
      const doc = await onUploadDocument(file);
      if (!doc) return; // e.g., guest limit modal triggered
      setUploadNotice(
        `Attached "${doc?.filename || file.name}"${
          doc?.chunk_count ? ` (${doc.chunk_count} chunks)` : ""
        }. Ready to ask!`
      );
      setTimeout(() => setUploadNotice(""), 4500);
      requestAnimationFrame(() => textareaRef.current?.focus());
    } catch (err) {
      if (err?.status === 403 && isGuest) {
        onGuestLimitReached?.();
      } else {
        setUploadError(err.message || "Failed to upload document.");
      }
    } finally {
      setUploading(false);
      setUploadingFileName("");
    }
  }

  async function handleFileSelect(e) {
    const file = e.target.files?.[0];
    e.target.value = "";
    await processFile(file);
  }

  function handleDragEnter(e) {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    dragDepthRef.current += 1;
    setIsDragging(true);
  }

  function handleDragOver(e) {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
  }

  function handleDragLeave(e) {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setIsDragging(false);
    }
  }

  async function handleDrop(e) {
    e.preventDefault();
    dragDepthRef.current = 0;
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      await processFile(file);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || uploading) return;
    setInput("");
    setUploadNotice("");
    if (!sending) {
      shouldAutoScrollRef.current = true;
    }
    onSendMessage(trimmed);
    requestAnimationFrame(() => textareaRef.current?.focus());
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  }

  return (
    <div
      className={`chat-container ${isDragging ? "dragging" : ""}`}
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      {isDragging && (
        <div className="drop-overlay" aria-hidden="true">
          <div className="drop-overlay-card">
            <Upload size={28} />
            <span>Drop PDF or TXT file to attach</span>
          </div>
        </div>
      )}
      <div
        ref={scrollContainerRef}
        className="chat-scroll"
        onScroll={handleChatScroll}
        onWheel={handleChatWheel}
      >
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
            <div className="starter-grid">
              {starterPrompts.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="starter-card"
                  onClick={() => onSendMessage(prompt)}
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="message-list">
            {messages.map((msg) => {
              const attachedDocs =
                msg.mode === "rag" ? getUniqueSourceDocs(msg.sources) : [];
              return (
              <div key={msg.query_log_id} className="turn-group">
                {/* User Message */}
                <div className="msg-row user">
                  <div className="msg-avatar user-avatar">
                    <User size={15} />
                  </div>
                  <div className="user-msg-col">
                    {attachedDocs.length > 0 && (
                      <div className="user-attached-docs">
                        {attachedDocs.map((docName) => (
                          <span key={docName} className="user-doc-pill" title={docName}>
                            <FileText size={12} />
                            <span>{docName}</span>
                          </span>
                        ))}
                      </div>
                    )}
                    {editingMsgId === msg.query_log_id ? (
                      <form
                        className="user-edit-box"
                        onSubmit={(e) => {
                          e.preventDefault();
                          const trimmed = editDraft.trim();
                          if (!trimmed) return;
                          setEditingMsgId(null);
                          onEditResendMessage?.(msg, trimmed);
                        }}
                      >
                        <textarea
                          rows={2}
                          className="user-edit-input"
                          value={editDraft}
                          autoFocus
                          onChange={(e) => setEditDraft(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Escape") {
                              setEditingMsgId(null);
                            } else if (e.key === "Enter" && !e.shiftKey) {
                              e.preventDefault();
                              const trimmed = editDraft.trim();
                              if (!trimmed) return;
                              setEditingMsgId(null);
                              onEditResendMessage?.(msg, trimmed);
                            }
                          }}
                        />
                        <div className="user-edit-actions">
                          <button
                            type="button"
                            className="btn-ghost btn-xs"
                            onClick={() => setEditingMsgId(null)}
                          >
                            Cancel
                          </button>
                          <button
                            type="submit"
                            className="btn-primary btn-xs"
                            disabled={!editDraft.trim() || sending}
                          >
                            Resend
                          </button>
                        </div>
                      </form>
                    ) : (
                      <div className="user-bubble-row">
                        {onEditResendMessage && !sending && (
                          <button
                            type="button"
                            className="msg-icon-btn user-edit-btn"
                            onClick={() => {
                              setEditDraft(msg.user_query);
                              setEditingMsgId(msg.query_log_id);
                            }}
                            title="Edit & resend"
                            aria-label="Edit and resend message"
                          >
                            <Pencil size={12} />
                          </button>
                        )}
                        <div className="msg-bubble user-bubble">{msg.user_query}</div>
                      </div>
                    )}
                  </div>
                </div>

                {/* Assistant Message */}
                <div className="msg-row assistant">
                  <div className="msg-avatar bot-avatar">
                    <Bot size={15} />
                  </div>
                  <div className="assistant-col">
                    <div className="msg-bubble bot-bubble markdown-body">
                      <ReactMarkdown components={markdownComponents}>
                        {linkifyPlainUrls(msg.bot_response)}
                      </ReactMarkdown>
                    </div>

                    <MessageActions
                      msg={msg}
                      sending={sending}
                      onSubmitFeedback={onSubmitFeedback}
                      onRemoveFeedback={onRemoveFeedback}
                      onRegenerate={onRegenerateMessage}
                      onCopied={() => onShowToast?.("Copied to clipboard")}
                    />
                  </div>
                </div>
              </div>
              );
            })}

            {sending && (
              <div className="turn-group">
                {pendingQuery && (
                  <div className="msg-row user">
                    <div className="msg-avatar user-avatar">
                      <User size={15} />
                    </div>
                    <div className="user-msg-col">
                      {(() => {
                        const docsToShow =
                          streamingMode === "rag" &&
                          getUniqueSourceDocs(streamingSources).length > 0
                            ? getUniqueSourceDocs(streamingSources)
                            : pendingAttachedNames;
                        return docsToShow.length > 0 ? (
                          <div className="user-attached-docs">
                            {docsToShow.map((docName) => (
                              <span key={docName} className="user-doc-pill" title={docName}>
                                <FileText size={12} />
                                <span>{docName}</span>
                              </span>
                            ))}
                          </div>
                        ) : null;
                      })()}
                      <div className="msg-bubble user-bubble">{pendingQuery}</div>
                    </div>
                  </div>
                )}
                <div className="msg-row assistant">
                  <div className="msg-avatar bot-avatar">
                    <Bot size={15} />
                  </div>
                  <div className="assistant-col">
                    {streamingAnswer ? (
                      <div className="msg-bubble bot-bubble markdown-body streaming-bubble">
                        <ReactMarkdown components={markdownComponents}>
                          {linkifyPlainUrls(streamingAnswer)}
                        </ReactMarkdown>
                      </div>
                    ) : (
                      <div className="msg-bubble bot-bubble typing-bubble">
                        <span className="dot" />
                        <span className="dot" />
                        <span className="dot" />
                        <span className="typing-label">Thinking...</span>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            <div ref={endRef} />
          </div>
        )}
      </div>

      {showScrollBottom && messages.length > 0 && (
        <button
          type="button"
          className="scroll-bottom-btn"
          onClick={scrollToBottom}
          aria-label="Scroll to bottom"
          title="Scroll to bottom"
        >
          <ArrowDown size={16} />
        </button>
      )}

      {uploading && (
        <div className="chat-success-banner" role="status">
          <Loader2 size={15} className="spin" />
          <span>Uploading &amp; indexing &ldquo;{uploadingFileName}&rdquo;... please wait a moment.</span>
        </div>
      )}

      {!uploading && uploadNotice && (
        <div className="chat-success-banner" role="status">
          <Check size={15} />
          <span>{uploadNotice}</span>
        </div>
      )}

      {(error || uploadError) && (
        <div className="chat-error-banner" role="alert">
          <AlertCircle size={15} />
          <span>{uploadError || error}</span>
          {isGuest && uploadError && onPromptSignIn && (
            <button
              type="button"
              className="btn-secondary btn-xs inline-signin-btn"
              onClick={onPromptSignIn}
            >
              Sign In
            </button>
          )}
        </div>
      )}

      {queuedMessages.length > 0 && (
        <div className="composer-queue-bar" aria-label="Queued messages">
          {queuedMessages.map((item, idx) => (
            <div key={item.id} className="composer-queue-chip">
              <Clock size={12} className="queue-icon" />
              <span className="queue-label">
                {idx === 0 ? "Next:" : `#${idx + 1}:`}
              </span>
              <span className="queue-text" title={item.query}>
                {item.query}
              </span>
              {item.attachedNames?.length > 0 && (
                <span
                  className="queue-doc-tag"
                  title={item.attachedNames.join(", ")}
                >
                  <FileText size={10} />
                  {item.attachedNames.length}
                </span>
              )}
              <button
                type="button"
                className="chip-remove-btn"
                onClick={() => onRemoveQueuedMessage?.(item.id)}
                aria-label={`Remove queued message ${item.query}`}
                title="Remove from queue"
              >
                <X size={12} />
              </button>
            </div>
          ))}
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
          onClick={() => {
            if (isGuest && isGuestLimitReached) {
              setUploadNotice("");
              setUploadError("");
              onGuestLimitReached?.();
              return;
            }
            fileInputRef.current?.click();
          }}
          disabled={uploading}
          aria-label="Upload PDF or TXT document"
          title={
            isGuest
              ? `Upload PDF or TXT (${guestDocCount}/2 guest limit)`
              : "Upload PDF or TXT to attach to next message"
          }
        >
          {uploading ? <Loader2 size={17} className="spin" /> : <Plus size={18} />}
        </button>

        <textarea
          ref={textareaRef}
          rows={1}
          placeholder={
            uploading
              ? "Indexing file, please wait..."
              : sending
              ? "Type next message (will queue)..."
              : "Message..."
          }
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={uploading}
        />
        <button
          type="button"
          className={`mic-btn ${listening ? "listening" : ""}`}
          onClick={toggleVoiceInput}
          disabled={uploading}
          aria-label={listening ? "Stop voice input" : "Voice input"}
          title={listening ? "Listening... click to stop" : "Voice input"}
        >
          {listening ? <MicOff size={16} /> : <Mic size={16} />}
        </button>
        {sending ? (
          <div className="composer-actions">
            {input.trim() && (
              <button
                type="submit"
                className="btn-primary send-btn"
                disabled={uploading}
                aria-label="Queue message"
                title="Queue message (sends after current reply)"
              >
                <Send size={15} />
              </button>
            )}
            <button
              type="button"
              className="btn-secondary send-btn stop-btn"
              onClick={onStopGenerating}
              aria-label="Stop generating"
              title="Stop generating"
            >
              <Square size={14} fill="currentColor" />
            </button>
          </div>
        ) : (
          <button
            type="submit"
            className="btn-primary send-btn"
            disabled={uploading || !input.trim()}
            aria-label="Send message"
          >
            <Send size={16} />
          </button>
        )}
      </form>
    </div>
  );
}
