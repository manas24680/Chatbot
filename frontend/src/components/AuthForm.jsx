import { useState } from "react";
import { AlertCircle, AlertTriangle, Eye, EyeOff, Loader2, MessageSquareDot } from "lucide-react";
import { api, saveAuth } from "../api/client";

export default function AuthForm({ onAuthenticated, onContinueAsGuest }) {
  const [mode, setMode] = useState("login");
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [showGuestWarning, setShowGuestWarning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const isRegister = mode === "register";

  function switchMode(nextMode) {
    setMode(nextMode);
    setError("");
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");

    const trimmedEmail = email.trim();
    const trimmedUser = username.trim();

    if (isRegister) {
      if (trimmedUser.length < 3) {
        setError("Username must be at least 3 characters.");
        return;
      }
      if (!trimmedEmail || !trimmedEmail.includes("@")) {
        setError("Please enter a valid email address.");
        return;
      }
      if (password.length < 6) {
        setError("Password must be at least 6 characters.");
        return;
      }
    } else {
      const digitsOnly = trimmedEmail.replace(/\D/g, "");
      if (!trimmedEmail || (!trimmedEmail.includes("@") && digitsOnly.length < 8)) {
        setError("Enter a valid email address or mobile number.");
        return;
      }
      if (!password) {
        setError("Password is required.");
        return;
      }
    }

    setLoading(true);
    try {
      const data = isRegister
        ? await api.register(trimmedUser, trimmedEmail, password)
        : await api.login(trimmedEmail, password);
      saveAuth(data.access_token, data.user);
      onAuthenticated(data.user, isRegister);
    } catch (err) {
      setError(err.message || "Authentication failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="auth-page">
      <div className="auth-card">
        <div className="auth-brand">
          <div className="brand-mark">
            <MessageSquareDot size={20} />
          </div>
          <div>
            <h1>Chatbot</h1>
            <p className="muted">Document-Aware AI Assistant</p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="auth-form" noValidate>
          {isRegister && (
            <label className="field">
              <span>Username</span>
              <input
                type="text"
                placeholder="alex_dev"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                autoComplete="username"
                disabled={loading}
              />
            </label>
          )}

          <label className="field">
            <span>{isRegister ? "Email" : "Email or Mobile Number"}</span>
            <input
              type={isRegister ? "email" : "text"}
              placeholder={
                isRegister ? "alex@company.com" : "alex@company.com or 9876543210"
              }
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              autoComplete={isRegister ? "email" : "username"}
              disabled={loading}
            />
          </label>

          <label className="field">
            <span>Password</span>
            <div className="password-wrap">
              <input
                type={showPassword ? "text" : "password"}
                placeholder={isRegister ? "Minimum 6 characters" : "Enter your password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete={isRegister ? "new-password" : "current-password"}
                disabled={loading}
              />
              <button
                type="button"
                className="icon-btn password-toggle"
                onClick={() => setShowPassword((prev) => !prev)}
                aria-label={showPassword ? "Hide password" : "Show password"}
              >
                {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
              </button>
            </div>
          </label>

          {error && (
            <div className="alert-error" role="alert">
              <AlertCircle size={15} />
              <span>{error}</span>
            </div>
          )}

          <button type="submit" className="btn-primary auth-submit" disabled={loading}>
            {loading ? (
              <>
                <Loader2 size={16} className="spin" />
                <span>{isRegister ? "Creating account..." : "Signing in..."}</span>
              </>
            ) : (
              <span>{isRegister ? "Create Account" : "Sign In"}</span>
            )}
          </button>
        </form>

        <div className="auth-switch-row">
          <span>
            {isRegister ? "Already have an account?" : "Don't have an account?"}
          </span>
          <button
            type="button"
            className="btn-secondary auth-switch-btn"
            onClick={() => switchMode(isRegister ? "login" : "register")}
            disabled={loading}
          >
            {isRegister ? "Sign In" : "Create Account"}
          </button>
          {onContinueAsGuest && (
            <button
              type="button"
              className="btn-ghost guest-skip-btn"
              onClick={() => setShowGuestWarning(true)}
              disabled={loading}
            >
              Skip &amp; Continue as Guest
            </button>
          )}
        </div>
      </div>

      {showGuestWarning && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Guest mode warning"
          onClick={() => setShowGuestWarning(false)}
        >
          <div className="guest-warning-modal" onClick={(e) => e.stopPropagation()}>
            <div className="guest-warning-title">
              <AlertTriangle size={18} />
              <span>Continue as Guest?</span>
            </div>
            <p className="guest-warning-body">
              Your chats and data will <strong>not be saved</strong> if you continue as a
              guest. If you want to save your chat history or upload documents, please sign
              in or create an account.
            </p>
            <div className="guest-warning-actions">
              <button
                type="button"
                className="btn-secondary"
                onClick={() => setShowGuestWarning(false)}
              >
                Go Back &amp; Sign In
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={() => {
                  setShowGuestWarning(false);
                  onContinueAsGuest();
                }}
              >
                Continue as Guest
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
