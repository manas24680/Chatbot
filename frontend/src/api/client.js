const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");

const TOKEN_KEY = "rag_chatbot_token";
const USER_KEY = "rag_chatbot_user";

let onUnauthorizedHandler = null;

export function setUnauthorizedHandler(handler) {
  onUnauthorizedHandler = handler;
}

export function getStoredToken() {
  return localStorage.getItem(TOKEN_KEY);
}

export function getStoredUser() {
  try {
    const raw = localStorage.getItem(USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function saveAuth(token, user) {
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearAuth() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

async function parseError(response) {
  try {
    const data = await response.json();
    if (typeof data?.detail === "string") return data.detail;
    if (Array.isArray(data?.detail)) {
      return data.detail.map((d) => d.msg || String(d)).join("; ");
    }
    return `Request failed (${response.status})`;
  } catch {
    return `Request failed (${response.status})`;
  }
}

export async function apiRequest(path, options = {}) {
  const { method = "GET", body, isFormData = false, auth = true } = options;
  const headers = {};

  if (auth) {
    const token = getStoredToken();
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
  }

  let payload = body;
  if (body !== undefined && !isFormData) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }

  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method,
      headers,
      body: payload,
    });
  } catch {
    throw new Error("Cannot reach backend API server. Verify FastAPI is running on port 8000.");
  }

  if (response.status === 401 && auth) {
    clearAuth();
    if (onUnauthorizedHandler) {
      onUnauthorizedHandler();
    }
    const msg = await parseError(response);
    throw new Error(msg || "Session expired. Please sign in again.");
  }

  if (!response.ok) {
    const msg = await parseError(response);
    const err = new Error(msg);
    err.status = response.status;
    throw err;
  }

  if (response.status === 204) return null;
  return response.json();
}

function buildClientDatetime() {
  const now = new Date();
  const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || "";
  const formatted = now.toLocaleString("en-US", {
    weekday: "long",
    year: "numeric",
    month: "long",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
    hour12: true,
  });
  return tz ? `${formatted} (${tz})` : formatted;
}

async function streamSse(path, body, { auth = true, signal, onMeta, onToken, onDone } = {}) {
  const headers = { "Content-Type": "application/json" };
  if (auth) {
    const token = getStoredToken();
    if (token) headers.Authorization = `Bearer ${token}`;
  }

  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    throw new Error("Cannot reach backend API server. Verify FastAPI is running on port 8000.");
  }

  if (response.status === 401 && auth) {
    clearAuth();
    if (onUnauthorizedHandler) onUnauthorizedHandler();
    const msg = await parseError(response);
    throw new Error(msg || "Session expired. Please sign in again.");
  }

  if (!response.ok) {
    const msg = await parseError(response);
    const err = new Error(msg);
    err.status = response.status;
    throw err;
  }

  if (!response.body) {
    throw new Error("Streaming is not supported by this browser.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let donePayload = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      const lines = block.split("\n");
      let eventType = "message";
      const dataLines = [];
      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) continue;

      let parsed;
      try {
        parsed = JSON.parse(dataLines.join("\n"));
      } catch {
        continue;
      }

      if (eventType === "meta") {
        onMeta?.(parsed);
      } else if (eventType === "token") {
        onToken?.(parsed.text || "");
      } else if (eventType === "done") {
        donePayload = parsed;
        onDone?.(parsed);
      } else if (eventType === "error") {
        const err = new Error(parsed.detail || "Streaming error.");
        err.status = parsed.status || 502;
        throw err;
      }
    }
  }

  return donePayload;
}

export const api = {
  health: () => apiRequest("/api/health", { auth: false }),

  // Auth
  register: (username, email, password) =>
    apiRequest("/api/auth/register", {
      method: "POST",
      body: { username, email, password },
      auth: false,
    }),
  login: (identifier, password) =>
    apiRequest("/api/auth/login", {
      method: "POST",
      body: { identifier, password },
      auth: false,
    }),
  me: () => apiRequest("/api/auth/me"),
  updateProfile: (profile) =>
    apiRequest("/api/auth/me", {
      method: "PUT",
      body: profile,
    }),
  uploadAvatar: (file) => {
    const formData = new FormData();
    formData.append("file", file);
    return apiRequest("/api/auth/me/avatar", {
      method: "POST",
      body: formData,
      isFormData: true,
    });
  },
  deleteAvatar: () =>
    apiRequest("/api/auth/me/avatar", { method: "DELETE" }),
  deleteAccount: () =>
    apiRequest("/api/auth/me", { method: "DELETE" }),
  fetchAvatarUrl: async () => {
    const token = getStoredToken();
    if (!token) return null;
    const response = await fetch(`${API_BASE}/api/auth/me/avatar?t=${Date.now()}`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!response.ok) return null;
    const blob = await response.blob();
    return URL.createObjectURL(blob);
  },

  // Documents
  listDocuments: () => apiRequest("/api/documents"),
  uploadDocument: (file) => {
    const formData = new FormData();
    formData.append("file", file);
    return apiRequest("/api/documents/upload", {
      method: "POST",
      body: formData,
      isFormData: true,
    });
  },
  deleteDocument: (docId) =>
    apiRequest(`/api/documents/${docId}`, { method: "DELETE" }),

  // Sessions & Chat
  listSessions: () => apiRequest("/api/sessions"),
  createSession: (title = "New Chat") =>
    apiRequest("/api/sessions", { method: "POST", body: { title } }),
  renameSession: (sessionId, title) =>
    apiRequest(`/api/sessions/${sessionId}`, { method: "PATCH", body: { title } }),
  deleteSession: (sessionId) =>
    apiRequest(`/api/sessions/${sessionId}`, { method: "DELETE" }),
  deleteMessage: (queryLogId) =>
    apiRequest(`/api/messages/${queryLogId}`, { method: "DELETE" }),
  getSessionMessages: (sessionId) =>
    apiRequest(`/api/sessions/${sessionId}/messages`),
  sendChat: ({ session_id, query, use_rag }) =>
    apiRequest("/api/chat", {
      method: "POST",
      body: {
        session_id: session_id ?? null,
        query,
        use_rag,
        client_datetime: buildClientDatetime(),
      },
    }),
  streamChat: ({
    session_id,
    query,
    use_rag,
    attached_doc_ids = [],
    signal,
    onMeta,
    onToken,
    onDone,
  }) =>
    streamSse(
      "/api/chat/stream",
      {
        session_id: session_id ?? null,
        query,
        use_rag,
        attached_doc_ids,
        client_datetime: buildClientDatetime(),
      },
      { auth: true, signal, onMeta, onToken, onDone }
    ),
  sendGuestChat: ({ guest_id, query, history, use_rag = true, attached_doc_ids = [] }) =>
    apiRequest("/api/chat/guest", {
      method: "POST",
      body: {
        guest_id: guest_id || null,
        query,
        history,
        use_rag,
        attached_doc_ids,
        client_datetime: buildClientDatetime(),
      },
      auth: false,
    }),
  streamGuestChat: ({
    guest_id,
    query,
    history,
    use_rag = true,
    attached_doc_ids = [],
    signal,
    onMeta,
    onToken,
    onDone,
  }) =>
    streamSse(
      "/api/chat/guest/stream",
      {
        guest_id: guest_id || null,
        query,
        history,
        use_rag,
        attached_doc_ids,
        client_datetime: buildClientDatetime(),
      },
      { auth: false, signal, onMeta, onToken, onDone }
    ),
  uploadGuestDocument: (guestId, file) => {
    const formData = new FormData();
    formData.append("guest_id", guestId);
    formData.append("file", file);
    return apiRequest("/api/chat/guest/documents/upload", {
      method: "POST",
      body: formData,
      isFormData: true,
      auth: false,
    });
  },
  deleteGuestDocument: (guestId, docId) =>
    apiRequest(
      `/api/chat/guest/documents/${docId}?guest_id=${encodeURIComponent(guestId)}`,
      { method: "DELETE", auth: false }
    ),

  // Feedback
  submitFeedback: ({ query_log_id, rating, comment }) =>
    apiRequest("/api/feedback", {
      method: "POST",
      body: { query_log_id, rating, comment: comment || null },
    }),
  deleteFeedback: (queryLogId) =>
    apiRequest(`/api/feedback/${queryLogId}`, { method: "DELETE" }),

  // Analytics
  getAnalytics: () => apiRequest("/api/analytics"),
};
