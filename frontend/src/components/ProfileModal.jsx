import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  Calendar,
  Camera,
  Check,
  Loader2,
  Pencil,
  Trash2,
  User,
  X,
} from "lucide-react";
import { api, getStoredToken, saveAuth } from "../api/client";
import { COUNTRY_CODES, getCountryRule, splitStoredPhone } from "../data/countryCodes";
import { CITY_SUGGESTIONS } from "../data/cities";

const GENDER_OPTIONS = [
  "",
  "Prefer not to say",
  "Female",
  "Male",
  "Non-binary",
  "Other",
];

function isoToDmy(iso) {
  const m = (iso || "").trim().match(/^(\d{4})-(\d{2})-(\d{2})$/);
  return m ? `${m[3]}/${m[2]}/${m[1]}` : (iso || "");
}

function dmyToIso(dmy) {
  const m = (dmy || "").trim().match(/^(\d{2})\/(\d{2})\/(\d{4})$/);
  return m ? `${m[3]}-${m[2]}-${m[1]}` : "";
}

function formatDobInput(raw) {
  const digits = (raw || "").replace(/\D/g, "").slice(0, 8);
  if (digits.length <= 2) return digits;
  if (digits.length <= 4) return `${digits.slice(0, 2)}/${digits.slice(2)}`;
  return `${digits.slice(0, 2)}/${digits.slice(2, 4)}/${digits.slice(4)}`;
}

function buildInitialForm(user) {
  const { countryCode, digits } = splitStoredPhone(user?.phone);
  return {
    username: user?.username || "",
    first_name: user?.first_name || "",
    last_name: user?.last_name || "",
    dob: isoToDmy(user?.dob),
    gender: user?.gender || "",
    countryCode,
    phoneDigits: digits,
    location: user?.location || "",
  };
}

export default function ProfileModal({
  user,
  avatarUrl,
  isNewSignup = false,
  onClose,
  onUserUpdated,
  onAvatarUpdated,
  onAccountDeleted,
}) {
  const fileInputRef = useRef(null);
  const dobPickerRef = useRef(null);
  const closeTimerRef = useRef(null);
  const [form, setForm] = useState(() => buildInitialForm(user));
  const [isEditing, setIsEditing] = useState(isNewSignup);
  const [saving, setSaving] = useState(false);
  const [uploadingPhoto, setUploadingPhoto] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [ackDeleteWarning, setAckDeleteWarning] = useState(false);
  const [deletingAccount, setDeletingAccount] = useState(false);
  const [error, setError] = useState("");
  const [savedMessage, setSavedMessage] = useState("");
  const [locationFocused, setLocationFocused] = useState(false);

  const locationSuggestions = (() => {
    const q = (form.location || "").trim().toLowerCase();
    const list = q
      ? CITY_SUGGESTIONS.filter((city) => city.toLowerCase().includes(q))
      : CITY_SUGGESTIONS;
    return list.slice(0, 6);
  })();

  useEffect(() => {
    return () => {
      if (closeTimerRef.current) clearTimeout(closeTimerRef.current);
    };
  }, []);

  useEffect(() => {
    setForm(buildInitialForm(user));
    setIsEditing(isNewSignup);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [user?.id, isNewSignup]);

  useEffect(() => {
    function handleKey(e) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [onClose]);

  function handleChange(field, value) {
    setForm((prev) => ({ ...prev, [field]: value }));
    setSavedMessage("");
    setError("");
  }

  function syncUser(updatedUser) {
    const token = getStoredToken();
    if (token) {
      saveAuth(token, updatedUser);
    }
    onUserUpdated(updatedUser);
  }

  async function handlePhotoSelect(e) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    setError("");
    setSavedMessage("");
    const lower = file.name.toLowerCase();
    if (
      !lower.endsWith(".jpg") &&
      !lower.endsWith(".jpeg") &&
      !lower.endsWith(".png") &&
      !lower.endsWith(".webp")
    ) {
      setError("Please upload a JPG, PNG, or WEBP image.");
      return;
    }
    if (file.size > 2 * 1024 * 1024) {
      setError("Profile photo must be 2 MB or smaller.");
      return;
    }

    setUploadingPhoto(true);
    try {
      const updated = await api.uploadAvatar(file);
      syncUser(updated);
      await onAvatarUpdated(updated);
      setSavedMessage("Profile photo updated.");
    } catch (err) {
      setError(err.message || "Failed to upload photo.");
    } finally {
      setUploadingPhoto(false);
    }
  }

  async function handleRemovePhoto() {
    setError("");
    setSavedMessage("");
    setUploadingPhoto(true);
    try {
      const updated = await api.deleteAvatar();
      syncUser(updated);
      await onAvatarUpdated(updated);
      setSavedMessage("Profile photo removed.");
    } catch (err) {
      setError(err.message || "Failed to remove photo.");
    } finally {
      setUploadingPhoto(false);
    }
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setSavedMessage("");

    const trimmedUsername = (form.username || "").trim();
    if (trimmedUsername.length < 3) {
      setError("Username must be at least 3 characters.");
      return;
    }

    const trimmedDob = (form.dob || "").trim();
    let isoDob = "";
    if (trimmedDob) {
      isoDob = dmyToIso(trimmedDob);
      if (!isoDob) {
        setError("Enter Date of Birth in DD/MM/YYYY format (or pick from the calendar).");
        return;
      }
    }

    const rule = getCountryRule(form.countryCode);
    const cleanDigits = (form.phoneDigits || "").replace(/\D/g, "");
    let formattedPhone = "";
    if (cleanDigits) {
      if (cleanDigits.length < rule.min || cleanDigits.length > rule.max) {
        const expected =
          rule.min === rule.max ? `${rule.min}` : `${rule.min}–${rule.max}`;
        setError(`Phone number for ${rule.code} must be ${expected} digits.`);
        return;
      }
      formattedPhone = `${rule.code} ${cleanDigits}`;
    }

    setSaving(true);
    try {
      const updated = await api.updateProfile({
        username: trimmedUsername,
        first_name: form.first_name,
        last_name: form.last_name,
        dob: isoDob,
        gender: form.gender,
        phone: formattedPhone,
        location: form.location,
      });
      syncUser(updated);
      setSavedMessage("Profile details saved.");
      closeTimerRef.current = setTimeout(() => {
        onClose();
      }, 600);
    } catch (err) {
      setError(err.message || "Failed to save profile details.");
    } finally {
      setSaving(false);
    }
  }

  async function handleDeleteAccount() {
    setError("");
    setSavedMessage("");
    setDeletingAccount(true);
    try {
      await api.deleteAccount();
      onAccountDeleted?.();
    } catch (err) {
      setError(err.message || "Failed to delete account.");
      setDeletingAccount(false);
    }
  }

  const displayInitial = (
    form.first_name ||
    user?.first_name ||
    user?.username ||
    user?.email ||
    "U"
  )[0].toUpperCase();

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="profile-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h2>{isNewSignup ? "Complete Your Profile" : "Profile & Personal Details"}</h2>
            <p className="muted">
              {isNewSignup
                ? "Optional — add your details now or skip and update anytime from the top bar."
                : `${user.username} · ${user.email}`}
            </p>
          </div>
          <div className="modal-header-actions">
            {!isEditing && (
              <button
                type="button"
                className="btn-secondary btn-xs edit-profile-btn"
                onClick={() => {
                  setError("");
                  setSavedMessage("");
                  setIsEditing(true);
                }}
                aria-label="Edit profile"
                title="Edit profile"
              >
                <Pencil size={13} />
                <span>Edit Profile</span>
              </button>
            )}
            <button
              type="button"
              className="icon-btn"
              onClick={onClose}
              aria-label="Close profile dialog"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        {/* Photo row */}
        <div className="avatar-section">
          <div className="avatar-preview">
            {avatarUrl ? (
              <img src={avatarUrl} alt="Profile" />
            ) : (
              <span>{displayInitial}</span>
            )}
          </div>
          <div className="avatar-actions">
            {isEditing ? (
              <>
                <div className="avatar-btn-row">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".jpg,.jpeg,.png,.webp"
                    hidden
                    onChange={handlePhotoSelect}
                  />
                  <button
                    type="button"
                    className="btn-secondary btn-xs"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={uploadingPhoto}
                  >
                    {uploadingPhoto ? (
                      <>
                        <Loader2 size={14} className="spin" />
                        <span>Updating...</span>
                      </>
                    ) : (
                      <>
                        <Camera size={14} />
                        <span>{avatarUrl ? "Change Photo" : "Upload Photo"}</span>
                      </>
                    )}
                  </button>
                  {avatarUrl && (
                    <button
                      type="button"
                      className="btn-ghost btn-xs danger-text"
                      onClick={handleRemovePhoto}
                      disabled={uploadingPhoto}
                    >
                      <Trash2 size={14} />
                      <span>Remove</span>
                    </button>
                  )}
                </div>
                <span className="avatar-hint">JPG, PNG, or WEBP · max 2 MB</span>
              </>
            ) : (
              <>
                <span className="profile-view-name">
                  {[user.first_name, user.last_name].filter(Boolean).join(" ") ||
                    user.username}
                </span>
                <span className="avatar-hint">
                  Click &ldquo;Edit Profile&rdquo; to update your photo or details.
                </span>
              </>
            )}
          </div>
        </div>

        <form className="profile-form" onSubmit={handleSubmit}>
          <fieldset className="profile-fieldset" disabled={!isEditing}>
          <div className="profile-grid">
            <label className="field full-width">
              <span>Username</span>
              <input
                type="text"
                placeholder="e.g. alex_dev"
                value={form.username}
                onChange={(e) => handleChange("username", e.target.value)}
                minLength={3}
                maxLength={80}
                required
              />
            </label>

            <label className="field">
              <span>First Name</span>
              <input
                type="text"
                placeholder="e.g. Alex"
                value={form.first_name}
                onChange={(e) => handleChange("first_name", e.target.value)}
                maxLength={80}
              />
            </label>

            <label className="field">
              <span>Last Name</span>
              <input
                type="text"
                placeholder="e.g. Johnson"
                value={form.last_name}
                onChange={(e) => handleChange("last_name", e.target.value)}
                maxLength={80}
              />
            </label>

            <label className="field">
              <span>Date of Birth</span>
              <div className="dob-input-wrap">
                <input
                  type="text"
                  inputMode="numeric"
                  placeholder="DD/MM/YYYY"
                  value={form.dob}
                  onChange={(e) => handleChange("dob", formatDobInput(e.target.value))}
                  maxLength={10}
                />
                <input
                  ref={dobPickerRef}
                  type="date"
                  className="dob-hidden-picker"
                  value={dmyToIso(form.dob)}
                  max={new Date().toISOString().split("T")[0]}
                  onChange={(e) => handleChange("dob", isoToDmy(e.target.value))}
                  tabIndex={-1}
                  aria-hidden="true"
                />
                <button
                  type="button"
                  className="icon-btn dob-calendar-btn"
                  onClick={() => {
                    const picker = dobPickerRef.current;
                    if (!picker) return;
                    if (typeof picker.showPicker === "function") {
                      picker.showPicker();
                    } else {
                      picker.click();
                    }
                  }}
                  aria-label="Open calendar date picker"
                  title="Pick from calendar"
                >
                  <Calendar size={15} />
                </button>
              </div>
            </label>

            <label className="field">
              <span>Gender</span>
              <select
                value={form.gender}
                onChange={(e) => handleChange("gender", e.target.value)}
              >
                {GENDER_OPTIONS.map((opt) => (
                  <option key={opt || "none"} value={opt}>
                    {opt || "Select (optional)"}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>Phone Number</span>
              <div className="phone-input-wrap">
                <div className="country-code-picker">
                  <span className="country-code-display">
                    {form.countryCode} <span className="caret">▾</span>
                  </span>
                  <select
                    className="country-code-select"
                    value={form.countryCode}
                    onChange={(e) => {
                      const nextCode = e.target.value;
                      const nextRule = getCountryRule(nextCode);
                      setSavedMessage("");
                      setError("");
                      setForm((prev) => ({
                        ...prev,
                        countryCode: nextCode,
                        phoneDigits: (prev.phoneDigits || "")
                          .replace(/\D/g, "")
                          .slice(0, nextRule.max),
                      }));
                    }}
                    aria-label="Country code"
                  >
                    {COUNTRY_CODES.map((c) => (
                      <option key={c.code} value={c.code}>
                        {c.label}
                      </option>
                    ))}
                  </select>
                </div>
                <span className="phone-divider" aria-hidden="true">|</span>
                <input
                  type="tel"
                  inputMode="numeric"
                  className="phone-digits-input"
                  placeholder={(() => {
                    const r = getCountryRule(form.countryCode);
                    return r.min === r.max ? `${r.max} digits` : `${r.min}–${r.max} digits`;
                  })()}
                  value={form.phoneDigits}
                  onChange={(e) => {
                    const r = getCountryRule(form.countryCode);
                    handleChange(
                      "phoneDigits",
                      e.target.value.replace(/\D/g, "").slice(0, r.max)
                    );
                  }}
                  maxLength={getCountryRule(form.countryCode).max}
                />
              </div>
            </label>

            <label className="field">
              <span>Location</span>
              <div className="autocomplete-wrap">
                <input
                  type="text"
                  placeholder="Start typing a city..."
                  value={form.location}
                  onChange={(e) => handleChange("location", e.target.value)}
                  onFocus={() => setLocationFocused(true)}
                  onBlur={() => setTimeout(() => setLocationFocused(false), 140)}
                  maxLength={120}
                  autoComplete="off"
                />
                {isEditing && locationFocused && locationSuggestions.length > 0 && (
                  <ul className="autocomplete-list" role="listbox" aria-label="City suggestions">
                    {locationSuggestions.map((city) => (
                      <li key={city}>
                        <button
                          type="button"
                          className="autocomplete-item"
                          onMouseDown={(e) => {
                            e.preventDefault();
                            handleChange("location", city);
                            setLocationFocused(false);
                          }}
                        >
                          {city}
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </label>
          </div>
          </fieldset>

          {error && (
            <div className="alert-error" role="alert">
              <AlertCircle size={15} />
              <span>{error}</span>
            </div>
          )}

          {savedMessage && (
            <div className="alert-success" role="status">
              <Check size={15} />
              <span>{savedMessage}</span>
            </div>
          )}

          <div className="modal-footer">
            {isEditing ? (
              <>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => {
                    if (isNewSignup) {
                      onClose();
                    } else {
                      setForm(buildInitialForm(user));
                      setError("");
                      setSavedMessage("");
                      setIsEditing(false);
                    }
                  }}
                  disabled={deletingAccount || saving}
                >
                  {isNewSignup ? "Skip for now" : "Cancel"}
                </button>
                <button
                  type="submit"
                  className="btn-primary"
                  disabled={saving || deletingAccount}
                >
                  {saving ? (
                    <>
                      <Loader2 size={15} className="spin" />
                      <span>Saving...</span>
                    </>
                  ) : (
                    <>
                      <User size={15} />
                      <span>Save Profile</span>
                    </>
                  )}
                </button>
              </>
            ) : (
              <button type="button" className="btn-secondary" onClick={onClose}>
                Close
              </button>
            )}
          </div>
        </form>

        {!isNewSignup && (
          <div className="danger-zone">
            {!confirmDelete ? (
              <div className="danger-zone-row">
                <div>
                  <span className="danger-zone-title">Delete Account</span>
                  <span className="danger-zone-sub">
                    Permanently removes your account, chats, files, and logs.
                  </span>
                </div>
                <button
                  type="button"
                  className="btn-danger-outline btn-xs"
                  onClick={() => setConfirmDelete(true)}
                >
                  <Trash2 size={13} />
                  <span>Delete Account</span>
                </button>
              </div>
            ) : (
              <div className="danger-confirm-box" role="alert">
                <div className="danger-warning-heading">
                  <AlertTriangle size={16} />
                  <span>Warning: Permanent Action</span>
                </div>
                <p>
                  If you delete your account, all your data and history—including
                  conversations, uploaded documents, feedback, latency logs, and
                  your profile photo—will be <strong>permanently deleted and cannot be retrieved</strong>.
                </p>
                <label className="danger-ack-row">
                  <input
                    type="checkbox"
                    checked={ackDeleteWarning}
                    onChange={(e) => setAckDeleteWarning(e.target.checked)}
                    disabled={deletingAccount}
                  />
                  <span>I understand my data and history cannot be recovered.</span>
                </label>
                <div className="danger-confirm-actions">
                  <button
                    type="button"
                    className="btn-ghost btn-xs"
                    onClick={() => {
                      setConfirmDelete(false);
                      setAckDeleteWarning(false);
                    }}
                    disabled={deletingAccount}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    className="btn-danger btn-xs"
                    onClick={handleDeleteAccount}
                    disabled={deletingAccount || !ackDeleteWarning}
                  >
                    {deletingAccount ? (
                      <>
                        <Loader2 size={13} className="spin" />
                        <span>Deleting...</span>
                      </>
                    ) : (
                      <span>Yes, Delete My Account</span>
                    )}
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
