import { useEffect, useRef, useState } from "react";
import { Check, Languages, Loader2, X } from "lucide-react";

const SCRIPT_ID = "google-translate-script";
const HOST_ID = "gt-hidden-host";

const LANGUAGES = [
  { code: "en", label: "English" },
  { code: "hi", label: "Hindi (हिन्दी)" },
  { code: "es", label: "Spanish (Español)" },
  { code: "fr", label: "French (Français)" },
  { code: "de", label: "German (Deutsch)" },
  { code: "ar", label: "Arabic (العربية)" },
  { code: "zh-CN", label: "Chinese (中文)" },
  { code: "ja", label: "Japanese (日本語)" },
  { code: "ko", label: "Korean (한국어)" },
  { code: "pt", label: "Portuguese (Português)" },
  { code: "ru", label: "Russian (Русский)" },
  { code: "it", label: "Italian (Italiano)" },
  { code: "bn", label: "Bengali (বাংলা)" },
  { code: "mr", label: "Marathi (मराठी)" },
  { code: "ta", label: "Tamil (தமிழ்)" },
  { code: "te", label: "Telugu (తెలుగు)" },
  { code: "gu", label: "Gujarati (ગુજરાતી)" },
  { code: "pa", label: "Punjabi (ਪੰਜਾਬੀ)" },
  { code: "ur", label: "Urdu (اردو)" },
];

function getActiveLangFromCookie() {
  const m = document.cookie.match(/(?:^|;\s*)googtrans=\/[^/]+\/([^;]+)/);
  return m ? decodeURIComponent(m[1]) : "en";
}

function setGoogTransCookie(code) {
  const host = window.location.hostname;
  if (code === "en") {
    document.cookie = "googtrans=; path=/; max-age=0";
    document.cookie = `googtrans=; path=/; domain=${host}; max-age=0`;
    document.cookie = `googtrans=; path=/; domain=.${host}; max-age=0`;
  } else {
    document.cookie = `googtrans=/en/${code}; path=/`;
    if (host && host !== "localhost" && host !== "127.0.0.1") {
      document.cookie = `googtrans=/en/${code}; path=/; domain=.${host}`;
    }
  }
}

function ensureGoogleHost() {
  let host = document.getElementById(HOST_ID);
  if (!host) {
    host = document.createElement("div");
    host.id = HOST_ID;
    host.style.position = "fixed";
    host.style.left = "-9999px";
    host.style.top = "-9999px";
    host.style.width = "1px";
    host.style.height = "1px";
    host.style.overflow = "hidden";
    host.setAttribute("aria-hidden", "true");
    document.body.appendChild(host);
  }
  return host;
}

let translateInstanceCreated = false;

function initTranslateInstance() {
  if (translateInstanceCreated) return true;
  if (!window.google?.translate?.TranslateElement) return false;
  const host = ensureGoogleHost();
  new window.google.translate.TranslateElement(
    {
      pageLanguage: "en",
      autoDisplay: false,
      includedLanguages: LANGUAGES.map((l) => l.code).join(","),
    },
    HOST_ID
  );
  translateInstanceCreated = true;
  return true;
}

function loadGoogleTranslateScript() {
  return new Promise((resolve, reject) => {
    ensureGoogleHost();
    if (document.querySelector(".goog-te-combo")) {
      resolve(true);
      return;
    }

    const waitForCombo = (attemptsLeft = 50) => {
      if (!translateInstanceCreated) {
        initTranslateInstance();
      }
      if (document.querySelector(".goog-te-combo")) {
        resolve(true);
        return;
      }
      if (attemptsLeft <= 0) {
        reject(new Error("Google Translate did not initialize. Check your internet or adblocker."));
        return;
      }
      setTimeout(() => waitForCombo(attemptsLeft - 1), 150);
    };

    if (window.google?.translate?.TranslateElement) {
      waitForCombo();
      return;
    }

    window.googleTranslateElementInit = () => {
      waitForCombo();
    };

    if (!document.getElementById(SCRIPT_ID)) {
      const script = document.createElement("script");
      script.id = SCRIPT_ID;
      script.src =
        "https://translate.google.com/translate_a/element.js?cb=googleTranslateElementInit";
      script.async = true;
      script.onerror = () =>
        reject(new Error("Could not load Google Translate. Check internet or adblocker."));
      document.body.appendChild(script);
    } else {
      waitForCombo();
    }
  });
}

export default function TranslateButton() {
  const [open, setOpen] = useState(false);
  const [selectedLang, setSelectedLang] = useState(() => getActiveLangFromCookie());
  const [applying, setApplying] = useState(false);
  const [error, setError] = useState("");
  const wrapRef = useRef(null);

  useEffect(() => {
    function handleOutside(e) {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) {
        setOpen(false);
      }
    }
    if (open) {
      document.addEventListener("mousedown", handleOutside);
    }
    return () => document.removeEventListener("mousedown", handleOutside);
  }, [open]);

  async function handleSelectLanguage(code) {
    setError("");
    setGoogTransCookie(code);

    if (code === "en") {
      setSelectedLang("en");
      setOpen(false);
      const combo = document.querySelector(".goog-te-combo");
      if (combo) {
        combo.value = "en";
        combo.dispatchEvent(new Event("change"));
      }
      window.location.reload();
      return;
    }

    setApplying(true);
    try {
      await loadGoogleTranslateScript();
      const combo = document.querySelector(".goog-te-combo");
      if (!combo) {
        throw new Error("Translator control unavailable. Try disabling adblocker and retrying.");
      }
      combo.value = code;
      combo.dispatchEvent(new Event("change"));
      setSelectedLang(code);
      setOpen(false);
    } catch (err) {
      setError(err.message || "Translation failed.");
    } finally {
      setApplying(false);
    }
  }

  return (
    <div className="translate-wrap" ref={wrapRef}>
      <button
        type="button"
        className={`icon-btn translate-btn ${open ? "active" : ""}`}
        onClick={() => {
          setError("");
          setOpen((prev) => !prev);
        }}
        aria-label="Translate page"
        title="Translate page (Google Translate)"
      >
        <Languages size={17} />
      </button>

      {open && (
        <div className="translate-popover" role="dialog" aria-label="Translate page">
          <div className="translate-popover-header">
            <span>Translate Page</span>
            <button
              type="button"
              className="icon-btn"
              onClick={() => setOpen(false)}
              aria-label="Close translate menu"
            >
              <X size={14} />
            </button>
          </div>

          {applying && (
            <div className="translate-status">
              <Loader2 size={13} className="spin" />
              <span>Translating...</span>
            </div>
          )}

          {error && <div className="translate-error">{error}</div>}

          <ul className="translate-lang-list" role="listbox" aria-label="Select language">
            {LANGUAGES.map((lang) => {
              const active = selectedLang === lang.code;
              return (
                <li key={lang.code}>
                  <button
                    type="button"
                    className={`translate-lang-item ${active ? "active" : ""}`}
                    onClick={() => handleSelectLanguage(lang.code)}
                    disabled={applying}
                  >
                    <span>{lang.label}</span>
                    {active && <Check size={13} />}
                  </button>
                </li>
              );
            })}
          </ul>

          <p className="translate-hint">Powered by Google Translate</p>
        </div>
      )}
    </div>
  );
}
