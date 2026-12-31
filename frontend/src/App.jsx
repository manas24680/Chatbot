import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  Check,
  Download,
  FileText,
  Loader2,
  LogIn,
  LogOut,
  MessageCircle,
  MessageSquareDot,
  MessageSquareText,
  PanelLeftClose,
  PanelLeftOpen,
} from "lucide-react";
import {
  api,
  clearAuth,
  getStoredToken,
  getStoredUser,
  saveAuth,
  setUnauthorizedHandler,
} from "./api/client";
import AnalyticsDashboard from "./components/AnalyticsDashboard";
import AuthForm from "./components/AuthForm";
import ChatWindow from "./components/ChatWindow";
import ProfileModal from "./components/ProfileModal";
import Sidebar from "./components/Sidebar";
import TranslateButton from "./components/TranslateButton";

const MAX_GUEST_DOCS = 2;

function createGuestId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `guest-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export default function App() {
  const [user, setUser] = useState(getStoredUser);
  const [isGuest, setIsGuest] = useState(false);
  const [guestId, setGuestId] = useState("");
  const [guestDocs, setGuestDocs] = useState([]);
  const [guestLimitModalOpen, setGuestLimitModalOpen] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(null);
  const [deletingConfirmed, setDeletingConfirmed] = useState(false);
  const [toastMsg, setToastMsg] = useState("");
  const toastTimerRef = useRef(null);
  const [avatarUrl, setAvatarUrl] = useState(null);
  const [profileOpen, setProfileOpen] = useState(false);
  const [isNewSignupProfile, setIsNewSignupProfile] = useState(false);
  const [checkingAuth, setCheckingAuth] = useState(Boolean(getStoredToken()));
  const [activeTab, setActiveTab] = useState("chat");
  const [focusTrigger, setFocusTrigger] = useState(0);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [loadingMessages, setLoadingMessages] = useState(false);

  const [documents, setDocuments] = useState([]);
  const [pendingDocs, setPendingDocs] = useState([]);
  const [guestUploadedCount, setGuestUploadedCount] = useState(0);
  const [pendingAttachedNames, setPendingAttachedNames] = useState([]);
  const [useRag, setUseRag] = useState(true);

  const [sending, setSending] = useState(false);
  const [queuedMessages, setQueuedMessages] = useState([]);
  const [pendingQuery, setPendingQuery] = useState("");
  const [streamingAnswer, setStreamingAnswer] = useState("");
  const [streamingMode, setStreamingMode] = useState(null);
  const [streamingSources, setStreamingSources] = useState([]);
  const [chatError, setChatError] = useState("");
  const streamAbortRef = useRef(null);
  const sendingRef = useRef(false);
  const streamingAnswerRef = useRef("");
  const streamingMetaRef = useRef({
    mode: "general",
    sources: [],
    session_id: null,
    attachedIds: [],
    attachedNames: [],
  });

  const showToast = useCallback((message) => {
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    setToastMsg(message);
    toastTimerRef.current = setTimeout(() => {
      setToastMsg("");
      toastTimerRef.current = null;
    }, 2000);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, []);

  const refreshAvatar = useCallback(async (targetUser) => {
    if (!targetUser?.has_avatar) {
      setAvatarUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return null;
      });
      return;
    }
    try {
      const nextUrl = await api.fetchAvatarUrl();
      setAvatarUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return nextUrl;
      });
    } catch {
      // Keep existing state silently if avatar fetch fails
    }
  }, []);

  function abortActiveStream() {
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
      streamAbortRef.current = null;
    }
  }

  const handleLogout = useCallback(() => {
    abortActiveStream();
    clearAuth();
    setUser(null);
    setIsGuest(false);
    setGuestId("");
    setGuestDocs([]);
    setGuestLimitModalOpen(false);
    setConfirmDelete(null);
    setDeletingConfirmed(false);
    setAvatarUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
    setProfileOpen(false);
    setIsNewSignupProfile(false);
    setSessions([]);
    setActiveSessionId(null);
    setMessages([]);
    setDocuments([]);
    setPendingDocs([]);
    setGuestUploadedCount(0);
    setPendingAttachedNames([]);
    sendingRef.current = false;
    streamingMetaRef.current = {
      mode: "general",
      sources: [],
      session_id: null,
      attachedIds: [],
      attachedNames: [],
    };
    setSending(false);
    setQueuedMessages([]);
    setPendingQuery("");
    setStreamingAnswer("");
    setStreamingMode(null);
    setStreamingSources([]);
    setChatError("");
    setActiveTab("chat");
  }, []);

  function handleExitGuestToSignIn() {
    abortActiveStream();
    setIsGuest(false);
    setGuestId("");
    setGuestDocs([]);
    setPendingDocs([]);
    setGuestUploadedCount(0);
    setPendingAttachedNames([]);
    setGuestLimitModalOpen(false);
    setConfirmDelete(null);
    setDeletingConfirmed(false);
    setMessages([]);
    setChatError("");
    setPendingQuery("");
    setStreamingAnswer("");
    setStreamingMode(null);
    setStreamingSources([]);
    streamingMetaRef.current = {
      mode: "general",
      sources: [],
      session_id: null,
      attachedIds: [],
      attachedNames: [],
    };
    sendingRef.current = false;
    setSending(false);
    setQueuedMessages([]);
    setActiveTab("chat");
  }

  useEffect(() => {
    setUnauthorizedHandler(handleLogout);
    return () => setUnauthorizedHandler(null);
  }, [handleLogout]);

  useEffect(() => {
    let cancelled = false;
    async function verifySession() {
      const token = getStoredToken();
      if (!token) {
        setCheckingAuth(false);
        return;
      }
      try {
        const me = await api.me();
        if (!cancelled) {
          setUser(me);
          const token = getStoredToken();
          if (token) saveAuth(token, me);
          refreshAvatar(me);
        }
      } catch {
        if (!cancelled) handleLogout();
      } finally {
        if (!cancelled) setCheckingAuth(false);
      }
    }
    verifySession();
    return () => {
      cancelled = true;
    };
  }, [handleLogout]);

  const loadWorkspaceData = useCallback(async () => {
    try {
      const [docs, sess] = await Promise.all([
        api.listDocuments(),
        api.listSessions(),
      ]);
      setDocuments(docs);
      setSessions(sess);
    } catch (err) {
      setChatError(err.message || "Failed to load workspace data.");
    }
  }, []);

  const refreshDocuments = useCallback(async () => {
    const docs = await api.listDocuments();
    setDocuments(docs);
  }, []);

  const handleSidebarDocUploaded = useCallback((doc) => {
    if (!doc) return;
    setPendingDocs((prev) =>
      prev.some((d) => d.id === doc.id) ? prev : [...prev, doc]
    );
    setUseRag(true);
  }, []);

  const handleUploadDocument = useCallback(
    async (file) => {
      if (isGuest) {
        if (guestUploadedCount >= MAX_GUEST_DOCS) {
          setGuestLimitModalOpen(true);
          return null;
        }
        const activeGuestId = guestId || createGuestId();
        if (!guestId) setGuestId(activeGuestId);
        const uploaded = await api.uploadGuestDocument(activeGuestId, file);
        setGuestDocs((prev) => [uploaded, ...prev]);
        setGuestUploadedCount((n) => n + 1);
        setPendingDocs((prev) =>
          prev.some((d) => d.id === uploaded.id) ? prev : [...prev, uploaded]
        );
        setUseRag(true);
        return uploaded;
      }
      const uploaded = await api.uploadDocument(file);
      await refreshDocuments();
      setPendingDocs((prev) =>
        prev.some((d) => d.id === uploaded.id) ? prev : [...prev, uploaded]
      );
      setUseRag(true);
      return uploaded;
    },
    [isGuest, guestUploadedCount, guestId, refreshDocuments]
  );

  const handleDetachPendingDoc = useCallback((docId) => {
    setPendingDocs((prev) => prev.filter((d) => d.id !== docId));
  }, []);

  const handleDeleteDocument = useCallback(
    async (docId) => {
      if (isGuest) {
        if (guestId) {
          await api.deleteGuestDocument(guestId, docId);
        }
        setGuestDocs((prev) => prev.filter((d) => d.id !== docId));
        setPendingDocs((prev) => prev.filter((d) => d.id !== docId));
        setGuestUploadedCount((n) => Math.max(0, n - 1));
        return;
      }
      await api.deleteDocument(docId);
      setPendingDocs((prev) => prev.filter((d) => d.id !== docId));
      await refreshDocuments();
    },
    [isGuest, guestId, refreshDocuments]
  );

  const requestDeleteDocument = useCallback(
    (docId, anchorRect = null) => {
      const pool = isGuest ? [...pendingDocs, ...guestDocs] : [...pendingDocs, ...documents];
      const target = pool.find((d) => d.id === docId);
      setConfirmDelete({
        type: "document",
        id: docId,
        label: target?.filename || "this document",
        anchorRect,
      });
    },
    [isGuest, pendingDocs, guestDocs, documents]
  );

  const requestDeleteSession = useCallback(
    (sessionId, anchorRect = null) => {
      const target = sessions.find((s) => s.id === sessionId);
      setConfirmDelete({
        type: "session",
        id: sessionId,
        label: target?.title || "this conversation",
        anchorRect,
      });
    },
    [sessions]
  );

  async function executeConfirmedDelete() {
    if (!confirmDelete || deletingConfirmed) return;
    setDeletingConfirmed(true);
    setChatError("");
    try {
      if (confirmDelete.type === "session") {
        await handleDeleteSession(confirmDelete.id);
        showToast("Chat deleted");
      } else {
        await handleDeleteDocument(confirmDelete.id);
        showToast("Document removed");
      }
      setConfirmDelete(null);
    } catch (err) {
      setChatError(err.message || `Failed to delete ${confirmDelete.type}.`);
    } finally {
      setDeletingConfirmed(false);
    }
  }

  useEffect(() => {
    if (!confirmDelete) return;
    function onKeyDown(e) {
      if (e.key === "Escape" && !deletingConfirmed) {
        setConfirmDelete(null);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [confirmDelete, deletingConfirmed]);

  useEffect(() => {
    if (user) {
      loadWorkspaceData();
    }
  }, [user, loadWorkspaceData]);

  const handleSelectSession = useCallback(async (sessionId) => {
    setActiveSessionId(sessionId);
    setActiveTab("chat");
    setFocusTrigger((n) => n + 1);
    setQueuedMessages([]);
    setChatError("");
    setLoadingMessages(true);
    try {
      const msgs = await api.getSessionMessages(sessionId);
      setMessages(msgs);
    } catch (err) {
      setChatError(err.message || "Failed to load messages.");
      setMessages([]);
    } finally {
      setLoadingMessages(false);
    }
  }, []);

  function handleNewChat() {
    setActiveSessionId(null);
    setMessages([]);
    setQueuedMessages([]);
    setChatError("");
    setActiveTab("chat");
    setFocusTrigger((n) => n + 1);
  }

  async function handleDeleteSession(sessionId) {
    try {
      await api.deleteSession(sessionId);
      setSessions((prev) => prev.filter((s) => s.id !== sessionId));
      if (activeSessionId === sessionId) {
        setActiveSessionId(null);
        setMessages([]);
      }
    } catch (err) {
      setChatError(err.message || "Failed to delete session.");
    }
  }

  const handleRemoveFeedback = useCallback(async (queryLogId) => {
    await api.deleteFeedback(queryLogId);
    setMessages((prev) =>
      prev.map((m) =>
        m.query_log_id === queryLogId ? { ...m, feedback: null } : m
      )
    );
    showToast("Feedback removed");
  }, [showToast]);

  const handleSubmitFeedback = useCallback(async (queryLogId, rating, comment = null) => {
    const saved = await api.submitFeedback({
      query_log_id: queryLogId,
      rating,
      comment,
    });
    setMessages((prev) =>
      prev.map((m) =>
        m.query_log_id === queryLogId ? { ...m, feedback: saved } : m
      )
    );
    showToast("Feedback saved");
    return saved;
  }, [showToast]);

  async function handleRenameSession(sessionId, newTitle) {
    try {
      const updated = await api.renameSession(sessionId, newTitle);
      setSessions((prev) =>
        prev.map((s) => (s.id === sessionId ? updated : s))
      );
      showToast("Chat renamed");
    } catch (err) {
      setChatError(err.message || "Failed to rename session.");
    }
  }

  function handleExportChat() {
    if (!messages.length) return;
    const activeSess = sessions.find((s) => s.id === activeSessionId);
    const title = activeSess?.title || (isGuest ? "Guest Chat" : "Chatbot Conversation");
    const lines = [`# ${title}`, `_Exported: ${new Date().toLocaleString()}_`, ""];
    for (const msg of messages) {
      lines.push(`## You\n\n${msg.user_query}\n`);
      lines.push(`## Chatbot (${msg.mode === "rag" ? "RAG" : "General"})\n\n${msg.bot_response}\n`);
      if (msg.sources?.length) {
        const cited = msg.sources
          .map((s) => `- ${s.document_name} (Page ${s.page}, ${Math.round((s.score || 0) * 100)}%)`)
          .join("\n");
        lines.push(`**Sources:**\n${cited}\n`);
      }
      lines.push("---\n");
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const safeSlug = title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "chat";
    const a = document.createElement("a");
    a.href = url;
    a.download = `${safeSlug}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function handleStopGenerating() {
    const partial = streamingAnswerRef.current.trim();
    const meta = streamingMetaRef.current;
    const q = pendingQuery;
    abortActiveStream();
    if (partial && q) {
      setMessages((prev) => [
        ...prev,
        {
          query_log_id: `stopped-${Date.now()}`,
          session_id: meta.session_id ?? activeSessionId,
          user_query: q,
          bot_response: partial,
          mode: meta.mode || "general",
          sources: meta.sources || [],
          attached_doc_ids: meta.attachedIds || [],
          attached_doc_names: meta.attachedNames || [],
          latency: null,
          stopped: true,
          feedback: null,
          created_at: new Date().toISOString(),
        },
      ]);
    }
    streamingAnswerRef.current = "";
    streamingMetaRef.current = {
      mode: "general",
      sources: [],
      session_id: null,
      attachedIds: [],
      attachedNames: [],
    };
    setStreamingAnswer("");
    setStreamingMode(null);
    setStreamingSources([]);
    setPendingAttachedNames([]);
    setPendingQuery("");
    sendingRef.current = false;
    setSending(false);
  }

  const runSendMessage = useCallback(
    async ({
      query,
      attachedIds = [],
      attachedNames = [],
      historyMessages = null,
      useRagOverride = null,
    }) => {
      abortActiveStream();
      const controller = new AbortController();
      streamAbortRef.current = controller;
      sendingRef.current = true;
      const effectiveUseRag = useRagOverride ?? useRag;

      streamingAnswerRef.current = "";
      streamingMetaRef.current = {
        mode: "general",
        sources: [],
        session_id: activeSessionId,
        attachedIds,
        attachedNames,
      };
      setPendingQuery(query);
      setPendingAttachedNames(attachedNames);
      setStreamingAnswer("");
      setStreamingMode(null);
      setStreamingSources([]);
      setSending(true);
      setChatError("");

      try {
        const onMeta = (meta) => {
          streamingMetaRef.current = {
            ...streamingMetaRef.current,
            mode: meta.mode || "general",
            sources: meta.sources || [],
            session_id: meta.session_id ?? activeSessionId,
          };
          setStreamingMode(meta.mode || "general");
          setStreamingSources(meta.sources || []);
          if (meta.session_id != null) {
            setActiveSessionId(meta.session_id);
            if (!isGuest) {
              setSessions((prev) => {
                if (prev.some((s) => s.id === meta.session_id)) return prev;
                return [
                  {
                    id: meta.session_id,
                    title: query.slice(0, 50).trim() || "New Chat",
                    created_at: new Date().toISOString(),
                  },
                  ...prev,
                ];
              });
            }
          }
        };

        const onToken = (text) => {
          streamingAnswerRef.current += text;
          setStreamingAnswer(streamingAnswerRef.current);
        };

        if (isGuest) {
          const sourceMessages = historyMessages ?? messages;
          const historyPayload = sourceMessages.slice(-10).map((m) => ({
            user_query: m.user_query,
            bot_response: m.bot_response,
          }));
          const res = await api.streamGuestChat({
            guest_id: guestId || null,
            query,
            history: historyPayload,
            use_rag: effectiveUseRag,
            attached_doc_ids: attachedIds,
            signal: controller.signal,
            onMeta,
            onToken,
          });
          if (controller.signal.aborted || !res) return;
          const guestTurn = {
            query_log_id: `guest-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            session_id: null,
            user_query: query,
            bot_response: res.answer,
            mode: res.mode,
            sources: res.sources || [],
            attached_doc_ids: attachedIds,
            attached_doc_names: attachedNames,
            latency: res.latency,
            feedback: null,
            created_at: new Date().toISOString(),
          };
          setMessages((prev) => [...prev, guestTurn]);
          return;
        }

        const prevSessionId = activeSessionId;
        const res = await api.streamChat({
          session_id: activeSessionId,
          query,
          use_rag: effectiveUseRag,
          attached_doc_ids: attachedIds,
          signal: controller.signal,
          onMeta,
          onToken,
        });
        if (controller.signal.aborted || !res) return;

        const isNewSession =
          prevSessionId === null || prevSessionId !== res.session_id;
        setActiveSessionId(res.session_id);

        const newTurn = {
          query_log_id: res.query_log_id,
          session_id: res.session_id,
          user_query: query,
          bot_response: res.answer,
          mode: res.mode,
          sources: res.sources,
          attached_doc_ids: attachedIds,
          attached_doc_names: attachedNames,
          latency: res.latency,
          feedback: null,
          created_at: new Date().toISOString(),
        };
        setMessages((prev) => [...prev, newTurn]);

        if (isNewSession || messages.length === 0) {
          const updatedSessions = await api.listSessions();
          setSessions(updatedSessions);
        }
      } catch (err) {
        if (err?.name === "AbortError") return;
        setChatError(err.message || "Failed to send message.");
      } finally {
        if (streamAbortRef.current === controller) {
          streamAbortRef.current = null;
          sendingRef.current = false;
          streamingAnswerRef.current = "";
          streamingMetaRef.current = {
            mode: "general",
            sources: [],
            session_id: null,
            attachedIds: [],
            attachedNames: [],
          };
          setStreamingAnswer("");
          setStreamingMode(null);
          setStreamingSources([]);
          setPendingAttachedNames([]);
          setPendingQuery("");
          setSending(false);
        }
      }
    },
    [activeSessionId, isGuest, guestId, messages, useRag]
  );

  function handleSendMessage(query) {
    // One-shot attachments: capture currently queued file(s) and clear immediately
    const attachedIds = pendingDocs.map((d) => d.id);
    const attachedNames = pendingDocs.map((d) => d.filename);
    if (pendingDocs.length > 0) {
      setPendingDocs([]);
    }

    if (sendingRef.current || sending) {
      const queuedItem = {
        id: `q-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        query,
        attachedIds,
        attachedNames,
      };
      setQueuedMessages((prev) => [...prev, queuedItem]);
      return;
    }

    runSendMessage({ query, attachedIds, attachedNames });
  }

  const handleRemoveQueuedMessage = useCallback((queuedId) => {
    setQueuedMessages((prev) => prev.filter((item) => item.id !== queuedId));
  }, []);

  const getAvailableDocs = useCallback(() => {
    const source = isGuest
      ? [...guestDocs, ...pendingDocs]
      : [...documents, ...pendingDocs];
    const byId = new Map();
    for (const doc of source) {
      if (doc && doc.id != null && !byId.has(doc.id)) {
        byId.set(doc.id, doc);
      }
    }
    return Array.from(byId.values());
  }, [isGuest, guestDocs, documents, pendingDocs]);

  const resolveMessageAttachments = useCallback(
    (msg) => {
      if (!msg) {
        return { attachedIds: [], attachedNames: [], missingNames: [] };
      }

      const availableDocs = getAvailableDocs();
      const byId = new Map(availableDocs.map((d) => [d.id, d]));

      const findDocByName = (name) => {
        const target = (name || "").trim();
        if (!target) return null;
        const lower = target.toLowerCase();
        const exact = availableDocs
          .filter((d) => d.filename === target)
          .sort((a, b) => Number(b.id) - Number(a.id));
        if (exact.length > 0) return exact[0];

        const ci = availableDocs
          .filter((d) => (d.filename || "").toLowerCase() === lower)
          .sort((a, b) => Number(b.id) - Number(a.id));
        return ci.length > 0 ? ci[0] : null;
      };

      const recoverFromSources = (seenIds) => {
        const ids = [];
        const names = [];
        const missing = [];
        const seenNames = new Set();
        for (const src of msg.sources || []) {
          const name = (src?.document_name || "").trim();
          if (!name || seenNames.has(name)) continue;
          seenNames.add(name);
          const matched = findDocByName(name);
          if (matched) {
            if (!seenIds.has(matched.id)) {
              seenIds.add(matched.id);
              ids.push(matched.id);
              names.push(matched.filename);
            }
          } else {
            missing.push(name);
          }
        }
        return { ids, names, missing };
      };

      // In-session / stopped turn with recorded document IDs
      if (Array.isArray(msg.attached_doc_ids)) {
        const attachedIds = [];
        const attachedNames = [];
        const missingNames = [];
        const seenIds = new Set();

        msg.attached_doc_ids.forEach((rawId, idx) => {
          const directDoc = byId.get(rawId);
          if (directDoc) {
            if (!seenIds.has(directDoc.id)) {
              seenIds.add(directDoc.id);
              attachedIds.push(directDoc.id);
              attachedNames.push(directDoc.filename);
            }
          } else if (msg.attached_doc_names?.[idx]) {
            missingNames.push(msg.attached_doc_names[idx]);
          }
        });

        // If no explicit chips were attached yet the backend still ran RAG on sources, recover them
        if (
          attachedIds.length === 0 &&
          msg.attached_doc_ids.length === 0 &&
          msg.mode === "rag" &&
          Array.isArray(msg.sources) &&
          msg.sources.length > 0
        ) {
          const recovered = recoverFromSources(seenIds);
          return {
            attachedIds: recovered.ids,
            attachedNames: recovered.names,
            missingNames: recovered.missing,
          };
        }

        return { attachedIds, attachedNames, missingNames };
      }

      // History turn loaded from SQL (no attached_doc_ids column stored in DB)
      if (msg.mode === "rag" && Array.isArray(msg.sources) && msg.sources.length > 0) {
        const recovered = recoverFromSources(new Set());
        return {
          attachedIds: recovered.ids,
          attachedNames: recovered.names,
          missingNames: recovered.missing,
        };
      }

      return { attachedIds: [], attachedNames: [], missingNames: [] };
    },
    [getAvailableDocs]
  );

  const notifyMissingAttachments = useCallback(
    (attachedIds, missingNames) => {
      if (missingNames.length === 0) return;
      if (attachedIds.length === 0) {
        showToast(
          `Original file${missingNames.length > 1 ? "s" : ""} removed — resending without attachment`
        );
      } else {
        showToast(`Skipped removed file: ${missingNames.join(", ")}`);
      }
    },
    [showToast]
  );

  const handleRegenerateMessage = useCallback(
    async (msg) => {
      if (!msg?.user_query) return;
      if (sendingRef.current || sending) {
        showToast("Wait for the current reply to finish");
        return;
      }
      const { attachedIds, attachedNames, missingNames } = resolveMessageAttachments(msg);
      if (!isGuest && typeof msg.query_log_id === "number") {
        try {
          await api.deleteMessage(msg.query_log_id);
        } catch (err) {
          setChatError(err.message || "Failed to regenerate response.");
          return;
        }
      }
      notifyMissingAttachments(attachedIds, missingNames);
      const remainingMessages = messages.filter((m) => m.query_log_id !== msg.query_log_id);
      setMessages(remainingMessages);
      runSendMessage({
        query: msg.user_query,
        attachedIds,
        attachedNames,
        historyMessages: remainingMessages,
        useRagOverride: attachedIds.length > 0 ? true : null,
      });
    },
    [
      isGuest,
      sending,
      messages,
      resolveMessageAttachments,
      notifyMissingAttachments,
      runSendMessage,
      showToast,
    ]
  );

  const handleEditResendMessage = useCallback(
    async (msg, newQuery) => {
      const trimmed = (newQuery || "").trim();
      if (!trimmed) return;
      if (sendingRef.current || sending) {
        showToast("Wait for the current reply to finish");
        return;
      }
      const { attachedIds, attachedNames, missingNames } = resolveMessageAttachments(msg);
      if (!isGuest && typeof msg.query_log_id === "number") {
        try {
          await api.deleteMessage(msg.query_log_id);
        } catch (err) {
          setChatError(err.message || "Failed to edit message.");
          return;
        }
      }
      notifyMissingAttachments(attachedIds, missingNames);
      const remainingMessages = messages.filter((m) => m.query_log_id !== msg.query_log_id);
      setMessages(remainingMessages);
      runSendMessage({
        query: trimmed,
        attachedIds,
        attachedNames,
        historyMessages: remainingMessages,
        useRagOverride: attachedIds.length > 0 ? true : null,
      });
    },
    [
      isGuest,
      sending,
      messages,
      resolveMessageAttachments,
      notifyMissingAttachments,
      runSendMessage,
      showToast,
    ]
  );

  useEffect(() => {
    if (sending || sendingRef.current || chatError || queuedMessages.length === 0) {
      return;
    }
    const [nextItem, ...rest] = queuedMessages;
    setQueuedMessages(rest);
    runSendMessage(nextItem);
  }, [sending, queuedMessages, chatError, runSendMessage]);

  if (checkingAuth) {
    return (
      <div className="boot-screen">
        <Loader2 size={24} className="spin" />
        <span>Verifying session...</span>
      </div>
    );
  }

  if (!user && !isGuest) {
    return (
      <AuthForm
        onAuthenticated={(loggedInUser, isNewSignup) => {
          setIsGuest(false);
          setMessages([]);
          setUser(loggedInUser);
          refreshAvatar(loggedInUser);
          if (isNewSignup) {
            setIsNewSignupProfile(true);
            setProfileOpen(true);
          }
        }}
        onContinueAsGuest={() => {
          setIsGuest(true);
          setGuestId(createGuestId());
          setGuestDocs([]);
          setPendingDocs([]);
          setGuestUploadedCount(0);
          setPendingAttachedNames([]);
          setGuestLimitModalOpen(false);
          setMessages([]);
          setChatError("");
          setActiveTab("chat");
          setFocusTrigger((n) => n + 1);
        }}
      />
    );
  }

  const ragActive = useRag && pendingDocs.length > 0;
  const lastAssistantMode =
    messages.length > 0 ? messages[messages.length - 1].mode : null;
  const litMode = lastAssistantMode || (ragActive ? "rag" : "general");

  function handleToggleSidebar() {
    if (window.innerWidth <= 768) {
      setMobileSidebarOpen((prev) => !prev);
    } else {
      setSidebarOpen((prev) => !prev);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-left">
          <button
            type="button"
            className="icon-btn sidebar-toggle-btn"
            onClick={handleToggleSidebar}
            aria-label={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
            title={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
          >
            {sidebarOpen ? <PanelLeftClose size={17} /> : <PanelLeftOpen size={17} />}
          </button>

          <button
            type="button"
            className="brand-inline brand-home-btn"
            onClick={handleNewChat}
            title="Go to home screen"
          >
            <div className="brand-mark small">
              <MessageSquareDot size={15} />
            </div>
            <span className="brand-title">Chatbot</span>
          </button>

          <div className="mode-indicators" aria-label="Active response mode">
            <span
              className={`mode-segment ${litMode === "general" ? "lit-general" : ""}`}
              title="General mode"
            >
              <MessageCircle size={12} />
              <span>General</span>
            </span>
            <span className="mode-divider" aria-hidden="true">|</span>
            <span
              className={`mode-segment ${litMode === "rag" ? "lit-rag" : ""}`}
              title="RAG mode"
            >
              <FileText size={12} />
              <span>RAG</span>
            </span>
          </div>
        </div>

        <nav className="topbar-tabs" aria-label="Workspace view">
          <button
            type="button"
            className={`nav-tab ${activeTab === "chat" ? "active" : ""}`}
            onClick={() => {
              setActiveTab("chat");
              setFocusTrigger((n) => n + 1);
            }}
          >
            <MessageSquareText size={15} />
            <span>Chat</span>
          </button>
          {!isGuest && (
            <button
              type="button"
              className={`nav-tab ${activeTab === "analytics" ? "active" : ""}`}
              onClick={() => setActiveTab("analytics")}
            >
              <BarChart3 size={15} />
              <span>Analytics &amp; Logs</span>
            </button>
          )}
        </nav>

        <div className="topbar-right">
          {messages.length > 0 && activeTab === "chat" && (
            <button
              type="button"
              className="icon-btn"
              onClick={handleExportChat}
              aria-label="Export chat"
              title="Export chat as Markdown (.md)"
            >
              <Download size={17} />
            </button>
          )}
          <TranslateButton />
          {isGuest ? (
            <>
              <span className="guest-badge" title="Temporary guest session — chats are not saved">
                Guest
              </span>
              <button
                type="button"
                className="btn-primary btn-xs topbar-signin-btn"
                onClick={handleExitGuestToSignIn}
              >
                <LogIn size={14} />
                <span>Sign In</span>
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                className="user-pill clickable"
                title="Edit profile & personal details"
                onClick={() => {
                  setIsNewSignupProfile(false);
                  setProfileOpen(true);
                }}
              >
                {avatarUrl ? (
                  <img src={avatarUrl} alt="" className="user-avatar-img" />
                ) : (
                  <span className="user-initial">
                    {(user.first_name?.trim() || user.username || user.email || "U")[0].toUpperCase()}
                  </span>
                )}
                <span className="user-name">{user.first_name?.trim() || user.username}</span>
              </button>
              <button
                type="button"
                className="btn-ghost logout-btn"
                onClick={handleLogout}
                title="Log out"
              >
                <LogOut size={15} />
                <span>Logout</span>
              </button>
            </>
          )}
        </div>
      </header>

      <div className={`app-body ${sidebarOpen ? "" : "sidebar-hidden"}`}>
        {mobileSidebarOpen && (
          <div
            className="sidebar-backdrop"
            onClick={() => setMobileSidebarOpen(false)}
          />
        )}

        <Sidebar
          isGuest={isGuest}
          onPromptSignIn={handleExitGuestToSignIn}
          sessions={sessions}
          activeSessionId={activeSessionId}
          onSelectSession={handleSelectSession}
          onNewChat={handleNewChat}
          onRenameSession={handleRenameSession}
          onDeleteSession={requestDeleteSession}
          documents={documents}
          attachedCount={pendingDocs.length}
          attachedDocIds={pendingDocs.map((d) => d.id)}
          onDocumentsChange={refreshDocuments}
          onDocumentUploaded={handleSidebarDocUploaded}
          onAttachDocument={handleSidebarDocUploaded}
          onDetachDocument={handleDetachPendingDoc}
          onDeleteDocument={requestDeleteDocument}
          useRag={useRag}
          onToggleRag={setUseRag}
          mobileOpen={mobileSidebarOpen}
          onCloseMobile={() => setMobileSidebarOpen(false)}
        />

        <main className="main-panel">
          {activeTab === "chat" || isGuest ? (
            <ChatWindow
              isGuest={isGuest}
              isGuestLimitReached={isGuest && guestUploadedCount >= MAX_GUEST_DOCS}
              guestDocCount={guestUploadedCount}
              onPromptSignIn={handleExitGuestToSignIn}
              onGuestLimitReached={() => setGuestLimitModalOpen(true)}
              userName={isGuest ? "Guest" : user.first_name?.trim() || user.username}
              messages={messages}
              loadingMessages={loadingMessages}
              sending={sending}
              queuedMessages={queuedMessages}
              onRemoveQueuedMessage={handleRemoveQueuedMessage}
              pendingQuery={pendingQuery}
              pendingAttachedNames={pendingAttachedNames}
              streamingAnswer={streamingAnswer}
              streamingMode={streamingMode}
              streamingSources={streamingSources}
              error={chatError}
              ragActive={ragActive}
              documents={pendingDocs}
              focusTrigger={focusTrigger}
              isModalOpen={profileOpen || guestLimitModalOpen || Boolean(confirmDelete)}
              onSendMessage={handleSendMessage}
              onStopGenerating={handleStopGenerating}
              onUploadDocument={handleUploadDocument}
              onDeleteDocument={requestDeleteDocument}
              onSubmitFeedback={handleSubmitFeedback}
              onRemoveFeedback={handleRemoveFeedback}
              onRegenerateMessage={handleRegenerateMessage}
              onEditResendMessage={handleEditResendMessage}
              onShowToast={showToast}
            />
          ) : (
            <AnalyticsDashboard />
          )}
        </main>
      </div>

      {guestLimitModalOpen && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Guest upload limit reached"
        >
          <div className="guest-warning-modal">
            <div className="guest-warning-title">
              <AlertTriangle size={18} />
              <span>Sign In Required to Upload More</span>
            </div>
            <p className="guest-warning-body">
              You have reached the guest limit of <strong>{MAX_GUEST_DOCS} temporary files</strong>.
              Please sign in or create an account to upload more documents and save your
              chats and files permanently.
            </p>
            <div className="guest-warning-actions">
              <button
                type="button"
                className="btn-secondary"
                onClick={() => setGuestLimitModalOpen(false)}
              >
                Continue with Current Files
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={handleExitGuestToSignIn}
              >
                Sign In / Create Account
              </button>
            </div>
          </div>
        </div>
      )}

      {confirmDelete && (() => {
        const rect = confirmDelete.anchorRect;
        if (rect && typeof window !== "undefined") {
          const popWidth = 216;
          const popHeight = 104;
          const fitsRight = rect.right + 8 + popWidth <= window.innerWidth - 10;
          const left = fitsRight
            ? rect.right + 8
            : Math.max(10, Math.min(rect.right - popWidth, window.innerWidth - popWidth - 10));
          const top = Math.max(
            10,
            Math.min(
              fitsRight ? rect.top - 10 : rect.bottom + 6,
              window.innerHeight - popHeight - 10
            )
          );
          return (
            <div
              className="delete-popover-backdrop"
              onClick={() => {
                if (!deletingConfirmed) setConfirmDelete(null);
              }}
            >
              <div
                className="delete-popover"
                role="dialog"
                aria-modal="true"
                aria-label={confirmDelete.type === "session" ? "Confirm delete chat" : "Confirm delete document"}
                style={{ top: `${top}px`, left: `${left}px` }}
                onClick={(e) => e.stopPropagation()}
              >
                <div className="delete-popover-title">
                  {confirmDelete.type === "session" ? "Delete chat?" : "Delete document?"}
                </div>
                <div className="delete-popover-name" title={confirmDelete.label}>
                  {confirmDelete.label}
                </div>
                <div className="delete-popover-actions">
                  <button
                    type="button"
                    className="btn-secondary btn-compact"
                    disabled={deletingConfirmed}
                    onClick={() => setConfirmDelete(null)}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    className="btn-danger btn-compact"
                    disabled={deletingConfirmed}
                    onClick={executeConfirmedDelete}
                  >
                    {deletingConfirmed ? (
                      <Loader2 size={12} className="spin" />
                    ) : (
                      <span>Delete</span>
                    )}
                  </button>
                </div>
              </div>
            </div>
          );
        }
        return (
          <div
            className="modal-backdrop"
            role="dialog"
            aria-modal="true"
            aria-label={confirmDelete.type === "session" ? "Confirm delete chat" : "Confirm delete document"}
            onClick={() => {
              if (!deletingConfirmed) setConfirmDelete(null);
            }}
          >
            <div className="guest-warning-modal" onClick={(e) => e.stopPropagation()}>
              <div className="guest-warning-title">
                <AlertTriangle size={18} />
                <span>
                  {confirmDelete.type === "session" ? "Delete Chat?" : "Delete Document?"}
                </span>
              </div>
              <p className="guest-warning-body">
                Are you sure you want to delete <strong>&ldquo;{confirmDelete.label}&rdquo;</strong>?{" "}
                {confirmDelete.type === "session"
                  ? "This conversation and all its messages will be permanently deleted and cannot be recovered."
                  : isGuest
                    ? "This temporary file will be removed from your guest session."
                    : "This file and its indexed chunks will be permanently deleted and cannot be recovered."}
              </p>
              <div className="guest-warning-actions">
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={deletingConfirmed}
                  onClick={() => setConfirmDelete(null)}
                >
                  Cancel
                </button>
                <button
                  type="button"
                  className="btn-danger"
                  disabled={deletingConfirmed}
                  onClick={executeConfirmedDelete}
                >
                  {deletingConfirmed ? (
                    <>
                      <Loader2 size={14} className="spin" />
                      <span>Deleting...</span>
                    </>
                  ) : (
                    <span>Delete</span>
                  )}
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      {toastMsg && (
        <div className="copy-toast" role="status" aria-live="polite">
          <Check size={14} />
          <span>{toastMsg}</span>
        </div>
      )}

      {!isGuest && user && profileOpen && (
        <ProfileModal
          user={user}
          avatarUrl={avatarUrl}
          isNewSignup={isNewSignupProfile}
          onClose={() => {
            setProfileOpen(false);
            setIsNewSignupProfile(false);
          }}
          onUserUpdated={(updatedUser) => setUser(updatedUser)}
          onAvatarUpdated={refreshAvatar}
          onAccountDeleted={handleLogout}
        />
      )}
    </div>
  );
}