"""Privacy filter pipeline — automatic redaction of sensitive data.

Redacts API keys, tokens, emails, phones, JWT tokens, credential URLs,
and private IP addresses from text before storage.
"""

from __future__ import annotations

import re
from typing import Any

# ── Regex patterns ──────────────────────────────────────────────────────

# API keys: sk-..., api_key=***, token=***, Bearer ...
_RE_API_KEY = re.compile(
    r"(?i)\b(?:sk[-_ ]?[a-zA-Z0-9_.\-]{8,}|"
    r"api[_-]key[_-]?\s*[=:]\s*['\"]?[a-zA-Z0-9_\-.]{8,}|"
    r"['\"]?token['\"]?\s*[=:]\s*['\"]?[a-zA-Z0-9_\-.]{8,}|"
    r"bearer\s+[a-zA-Z0-9_\-.]{8,})\b"
)

# Emails
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# Phone numbers: Russian +7, US +1, 8-XXX, international
_RE_PHONE = re.compile(
    r"(?:\+7|8|(?:\+1))\s?\d{3}\s?\d{3}\s?\d{2}\s?\d{2}|"
    r"(?:\+\d{1,3}\s?)?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"
)

# JWT tokens: eyJ... (base64url-encoded 3-part tokens)
_RE_JWT = re.compile(r"\beyJ[a-zA-Z0-9\-_]{5,}\.+[a-zA-Z0-9\-_]{5,}\.+[a-zA-Z0-9\-_]{1,}\b")

# URLs with credentials: https://user:pass@host
_RE_CREDENTIAL_URL = re.compile(r"\bhttps?://[^:/\s]+:[^@\s]+@[^\s]+")

# Private IP addresses: 10.x.x.x, 172.16-31.x.x, 192.168.x.x
_RE_PRIVATE_IP = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3})\b"
)

# ── Default config ──────────────────────────────────────────────────────

privacy_filter_config: dict[str, bool] = {
    "redact_api_keys": True,
    "redact_emails": True,
    "redact_phones": True,
    "redact_jwt": True,
    "redact_credential_urls": True,
    "redact_private_ips": True,
}


def _redact_with(
    text: str,
    pattern: re.Pattern,
    placeholder: str,
    config_key: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Apply a single redaction pattern, tracking replacements.

    Args:
        text: Input text.
        pattern: Compiled regex pattern.
        placeholder: Replacement string (e.g. '[API_KEY]').
        config_key: Key in privacy_filter_config.

    Returns:
        Tuple of (redacted_text, redactions_list).
    """
    redactions: list[dict[str, Any]] = []
    config = privacy_filter_config.get(config_key, True)
    if not config:
        return text, redactions

    offset_adjust = 0

    for match in pattern.finditer(text):
        original_start = match.start()
        original_end = match.end()
        matched_text = match.group()

        # Adjust for previous replacements
        adjusted_start = original_start + offset_adjust
        adjusted_end = original_end + offset_adjust

        text = text[:adjusted_start] + placeholder + text[adjusted_end:]
        new_len = len(placeholder)
        orig_len = adjusted_end - adjusted_start
        offset_adjust += new_len - orig_len

        redactions.append({
            "type": config_key.replace("redact_", ""),
            "start": original_start,
            "end": original_end,
            "placeholder": placeholder,
            "matched": matched_text[:40] + ("..." if len(matched_text) > 40 else ""),
        })

    return text, redactions


# ── Public API ──────────────────────────────────────────────────────────


class PrivacyFilter:
    """Privacy filter for automatic sensitive data redaction.

    Applies regex-based redaction of common sensitive data types.
    All filters are optional and toggled via privacy_filter_config.
    """

    @staticmethod
    def redact_api_keys(text: str) -> str:
        """Redact API keys, tokens, and bearer tokens."""
        result, _ = _redact_with(text, _RE_API_KEY, "[API_KEY]", "redact_api_keys")
        return result

    @staticmethod
    def redact_emails(text: str) -> str:
        """Redact email addresses."""
        result, _ = _redact_with(text, _RE_EMAIL, "[EMAIL]", "redact_emails")
        return result

    @staticmethod
    def redact_phones(text: str) -> str:
        """Redact phone numbers."""
        result, _ = _redact_with(text, _RE_PHONE, "[PHONE]", "redact_phones")
        return result

    @staticmethod
    def redact_jwt_tokens(text: str) -> str:
        """Redact JWT tokens."""
        result, _ = _redact_with(text, _RE_JWT, "[JWT]", "redact_jwt")
        return result

    @staticmethod
    def redact_urls_with_credentials(text: str) -> str:
        """Redact URLs containing embedded credentials."""
        result, _ = _redact_with(text, _RE_CREDENTIAL_URL, "[CREDENTIAL_URL]", "redact_credential_urls")
        return result

    @staticmethod
    def redact_ip_addresses(text: str) -> str:
        """Redact private IP addresses."""
        result, _ = _redact_with(text, _RE_PRIVATE_IP, "[PRIVATE_IP]", "redact_private_ips")
        return result

    @staticmethod
    def filter_text(text: str) -> tuple[str, list[dict[str, Any]]]:
        """Run all enabled redaction filters on text.

        Ordering: credential URLs first (to avoid email false-positives),
        then API keys, JWT, emails, phones, IPs.

        Args:
            text: Text to filter.

        Returns:
            Tuple of (cleaned_text, redactions_list).
        """
        redactions: list[dict[str, Any]] = []

        # Credential URLs first (may contain emails/passwords)
        text, r = _redact_with(text, _RE_CREDENTIAL_URL, "[CREDENTIAL_URL]", "redact_credential_urls")
        redactions.extend(r)

        # API keys
        text, r = _redact_with(text, _RE_API_KEY, "[API_KEY]", "redact_api_keys")
        redactions.extend(r)

        # JWT tokens
        text, r = _redact_with(text, _RE_JWT, "[JWT]", "redact_jwt")
        redactions.extend(r)

        # Emails
        text, r = _redact_with(text, _RE_EMAIL, "[EMAIL]", "redact_emails")
        redactions.extend(r)

        # Phones
        text, r = _redact_with(text, _RE_PHONE, "[PHONE]", "redact_phones")
        redactions.extend(r)

        # Private IPs
        text, r = _redact_with(text, _RE_PRIVATE_IP, "[PRIVATE_IP]", "redact_private_ips")
        redactions.extend(r)

        return text, redactions


# ── Standalone helpers ──────────────────────────────────────────────────


def apply_privacy_filter(content: str) -> tuple[str, list[dict[str, Any]]]:
    """Standalone convenience function (creates PrivacyFilter internally).

    Args:
        content: Text to filter.

    Returns:
        Tuple of (cleaned_text, redactions_list).
    """
    return PrivacyFilter.filter_text(content)


def get_redaction_summary(redactions: list[dict[str, Any]]) -> str:
    """Generate a human-readable summary of redactions.

    Args:
        redactions: List of redaction dicts from filter_text().

    Returns:
        Multi-line summary string.
    """
    if not redactions:
        return "No redactions applied."

    counts: dict[str, int] = {}
    for r in redactions:
        t = r["type"]
        counts[t] = counts.get(t, 0) + 1

    lines = [f"Redacted {len(redactions)} item(s):"]
    for rtype, count in sorted(counts.items()):
        lines.append(f"  - {rtype}: {count}")
    return "\n".join(lines)
