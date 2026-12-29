export const COUNTRY_CODES = [
  { code: "+91", label: "India (+91)", min: 10, max: 10 },
  { code: "+1", label: "USA / Canada (+1)", min: 10, max: 10 },
  { code: "+44", label: "UK (+44)", min: 10, max: 10 },
  { code: "+61", label: "Australia (+61)", min: 9, max: 9 },
  { code: "+971", label: "UAE (+971)", min: 9, max: 9 },
  { code: "+966", label: "Saudi Arabia (+966)", min: 9, max: 9 },
  { code: "+65", label: "Singapore (+65)", min: 8, max: 8 },
  { code: "+81", label: "Japan (+81)", min: 10, max: 10 },
  { code: "+82", label: "South Korea (+82)", min: 9, max: 10 },
  { code: "+86", label: "China (+86)", min: 11, max: 11 },
  { code: "+49", label: "Germany (+49)", min: 10, max: 11 },
  { code: "+33", label: "France (+33)", min: 9, max: 9 },
  { code: "+39", label: "Italy (+39)", min: 9, max: 10 },
  { code: "+34", label: "Spain (+34)", min: 9, max: 9 },
  { code: "+31", label: "Netherlands (+31)", min: 9, max: 9 },
  { code: "+55", label: "Brazil (+55)", min: 10, max: 11 },
  { code: "+52", label: "Mexico (+52)", min: 10, max: 10 },
  { code: "+27", label: "South Africa (+27)", min: 9, max: 9 },
  { code: "+234", label: "Nigeria (+234)", min: 10, max: 10 },
  { code: "+62", label: "Indonesia (+62)", min: 9, max: 12 },
  { code: "+63", label: "Philippines (+63)", min: 10, max: 10 },
  { code: "+60", label: "Malaysia (+60)", min: 9, max: 10 },
  { code: "+92", label: "Pakistan (+92)", min: 10, max: 10 },
  { code: "+880", label: "Bangladesh (+880)", min: 10, max: 10 },
  { code: "+94", label: "Sri Lanka (+94)", min: 9, max: 9 },
  { code: "+977", label: "Nepal (+977)", min: 10, max: 10 },
  { code: "+64", label: "New Zealand (+64)", min: 8, max: 10 },
  { code: "+7", label: "Russia / KZ (+7)", min: 10, max: 10 },
];

export const DEFAULT_COUNTRY_CODE = "+91";

export function getCountryRule(code) {
  return (
    COUNTRY_CODES.find((c) => c.code === code) ||
    COUNTRY_CODES[0]
  );
}

export function splitStoredPhone(stored) {
  const value = (stored || "").trim();
  if (!value) {
    return { countryCode: DEFAULT_COUNTRY_CODE, digits: "" };
  }
  const spaceMatch = value.match(/^(\+\d{1,4})\s+(.*)$/);
  if (spaceMatch) {
    const [, code, rest] = spaceMatch;
    if (COUNTRY_CODES.some((c) => c.code === code)) {
      return {
        countryCode: code,
        digits: rest.replace(/\D/g, ""),
      };
    }
  }
  // Match longest known prefix when stored without a space
  const sortedCodes = [...COUNTRY_CODES].sort((a, b) => b.code.length - a.code.length);
  for (const item of sortedCodes) {
    if (value.startsWith(item.code)) {
      return {
        countryCode: item.code,
        digits: value.slice(item.code.length).replace(/\D/g, ""),
      };
    }
  }
  return {
    countryCode: DEFAULT_COUNTRY_CODE,
    digits: value.replace(/\D/g, "").slice(0, 10),
  };
}
