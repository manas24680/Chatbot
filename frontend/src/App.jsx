import { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  FileText,
  Loader2,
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

export default function App() {
  const [user, setUser] = useState(getStoredUser);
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
  const [useRag, setUseRag] = useState(true);

  const [sending, setSending] = useState(false);
  const [pendingQuery, setPendingQuery] = useState("");
  const [chatError, setChatError] = useState("");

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

  const handleLogout = useCallback(() => {
    clearAuth();
    setUser(null);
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
    setSending(false);
    setPendingQuery("");
    setChatError("");
    setActiveTab("chat");
  }, []);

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

  const handleUploadDocument = useCallback(
    async (file) => {
      const uploaded = await api.uploadDocument(file);
      await refreshDocuments();
      setUseRag(true);
      return uploaded;
    },
    [refreshDocuments]
  );

  const handleDeleteDocument = useCallback(
    async (docId) => {
      await api.deleteDocument(docId);
      await refreshDocuments();
    },
    [refreshDocuments]
  );

  useEffect(() => {
    if (user) {
      loadWorkspaceData();
    }
  }, [user, loadWorkspaceData]);

  const handleSelectSession = useCallback(async (sessionId) => {
    setActiveSessionId(sessionId);
    setActiveTab("chat");
    setFocusTrigger((n) => n + 1);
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

  async function handleSendMessage(query) {
    setPendingQuery(query);
    setSending(true);
    setChatError("");
    try {
      const res = await api.sendChat({
        session_id: activeSessionId,
        query,
        use_rag: useRag,
      });

      const isNewSession = activeSessionId === null || activeSessionId !== res.session_id;
      setActiveSessionId(res.session_id);

      const newTurn = {
        query_log_id: res.query_log_id,
        session_id: res.session_id,
        user_query: query,
        bot_response: res.answer,
        mode: res.mode,
        sources: res.sources,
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
      setChatError(err.message || "Failed to send message.");
    } finally {
      setPendingQuery("");
      setSending(false);
    }
  }

  if (checkingAuth) {
    return (
      <div className="boot-screen">
        <Loader2 size={24} className="spin" />
        <span>Verifying session...</span>
      </div>
    );
  }

  if (!user) {
    return (
      <AuthForm
        onAuthenticated={(loggedInUser, isNewSignup) => {
          setUser(loggedInUser);
          refreshAvatar(loggedInUser);
          if (isNewSignup) {
            setIsNewSignupProfile(true);
            setProfileOpen(true);
          }
        }}
      />
    );
  }

  const ragActive = useRag && documents.length > 0;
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
          <button
            type="button"
            className={`nav-tab ${activeTab === "analytics" ? "active" : ""}`}
            onClick={() => setActiveTab("analytics")}
          >
            <BarChart3 size={15} />
            <span>Analytics &amp; Logs</span>
          </button>
        </nav>

        <div className="topbar-right">
          <TranslateButton />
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
          sessions={sessions}
          activeSessionId={activeSessionId}
          onSelectSession={handleSelectSession}
          onNewChat={handleNewChat}
          onDeleteSession={handleDeleteSession}
          documents={documents}
          onDocumentsChange={refreshDocuments}
          useRag={useRag}
          onToggleRag={setUseRag}
          mobileOpen={mobileSidebarOpen}
          onCloseMobile={() => setMobileSidebarOpen(false)}
        />

        <main className="main-panel">
          {activeTab === "chat" ? (
            <ChatWindow
              userName={user.first_name?.trim() || user.username}
              messages={messages}
              loadingMessages={loadingMessages}
              sending={sending}
              pendingQuery={pendingQuery}
              error={chatError}
              ragActive={ragActive}
              documents={documents}
              focusTrigger={focusTrigger}
              isModalOpen={profileOpen}
              onSendMessage={handleSendMessage}
              onUploadDocument={handleUploadDocument}
              onDeleteDocument={handleDeleteDocument}
            />
          ) : (
            <AnalyticsDashboard />
          )}
        </main>
      </div>

      {profileOpen && (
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
