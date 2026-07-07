"""Tests for memory_tree.pipeline.privacy."""

import pytest
from memory_tree.pipeline.privacy import (
    PrivacyFilter,
    apply_privacy_filter,
    get_redaction_summary,
    privacy_filter_config,
)


class TestPrivacyFilter:
    """Test suite for PrivacyFilter class."""

    # -----------------------------------------------------------------------
    # Helper
    # -----------------------------------------------------------------------

    def pf(self, **overrides) -> PrivacyFilter:
        config = dict(privacy_filter_config)
        config.update(overrides)
        return PrivacyFilter(config=config)

    # -----------------------------------------------------------------------
    # API key redaction
    # -----------------------------------------------------------------------

    def test_redact_openai_api_key(self):
        f = self.pf()
        text = "My key is sk-projABC123DEF456GHI."
        result = f.redact_api_keys(text)
        assert "[API_KEY]" in result
        assert "sk-projABC123DEF456GHI" not in result

    def test_redact_api_key_variants(self):
        f = self.pf()
        text = "API_KEY=abc123...i789 and token=xyz7890123456789"
        result = f.redact_api_keys(text)
        assert "[API_KEY]" in result
        assert "abc123def456ghi789" not in result
        assert "xyz7890123456789" not in result

    def test_redact_bearer_token(self):
        f = self.pf()
        text = "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9In0.dkjfhakjdhfkjahsd"
        result = f.redact_api_keys(text)
        assert "[API_KEY]" in result
        assert "Authorization:" in result  # prefix stays
        # Bearer token itself is fully replaced (prefix + token replaced as one)
        assert "eyJhbGci" not in result

    def test_api_key_short_string_not_redacted(self):
        """Short strings that look like keys but are too short should be left alone."""
        f = self.pf()
        text = "Short sk-x and api:x"
        result = f.redact_api_keys(text)
        assert result == text

    # -----------------------------------------------------------------------
    # Email redaction
    # -----------------------------------------------------------------------

    def test_redact_simple_email(self):
        f = self.pf()
        text = "Contact me at user@example.com"
        result = f.redact_emails(text)
        assert "[EMAIL]" in result
        assert "user@example.com" not in result

    def test_redact_email_with_dots(self):
        f = self.pf()
        text = "Email: firstname.lastname@company.co.uk"
        result = f.redact_emails(text)
        assert "[EMAIL]" in result
        assert "firstname.lastname@company.co.uk" not in result

    def test_redact_email_with_plus_addressing(self):
        f = self.pf()
        text = "Reach me at user+tag@mail.example.org"
        result = f.redact_emails(text)
        assert "[EMAIL]" in result
        assert "user+tag@mail.example.org" not in result

    def test_email_malformed_not_redacted(self):
        """Strings missing @ or domain shouldn't be matched."""
        f = self.pf()
        text = "This is not an email address"
        result = f.redact_emails(text)
        assert result == text

    # -----------------------------------------------------------------------
    # Phone redaction
    # -----------------------------------------------------------------------

    def test_redact_russian_phone_with_dashes(self):
        f = self.pf()
        text = "Call +7-912-345-67-89"
        result = f.redact_phones(text)
        assert "[PHONE]" in result
        assert "+7-912-345-67-89" not in result

    def test_redact_russian_phone_no_separators(self):
        f = self.pf()
        text = "Phone: +79123456789"
        result = f.redact_phones(text)
        assert "[PHONE]" in result
        assert "+79123456789" not in result

    def test_redact_russian_domestic(self):
        f = self.pf()
        text = "Local: 8 912 345 67 89"
        result = f.redact_phones(text)
        assert "[PHONE]" in result
        assert "8 912 345 67 89" not in result

    def test_redact_us_phone(self):
        f = self.pf()
        text = "US: +1 555 123 4567"
        result = f.redact_phones(text)
        assert "[PHONE]" in result
        assert "+1 555 123 4567" not in result

    def test_phone_short_number_not_redacted(self):
        """Short number sequences shouldn't be caught."""
        f = self.pf()
        text = "Version 8.0 has been released"
        result = f.redact_phones(text)
        assert result == text

    # -----------------------------------------------------------------------
    # JWT redaction
    # -----------------------------------------------------------------------

    def test_redact_jwt(self):
        f = self.pf()
        jwt = "eyJhbG.eyJzdWI.xMjM0"
        text = f"Token: {jwt}"
        result = f.redact_jwt_tokens(text)
        assert "[JWT]" in result
        assert jwt not in result

    def test_jwt_short_not_redacted(self):
        """Short base64-like strings should not be matched."""
        f = self.pf()
        text = "Just an eyJ string that is too short"
        result = f.redact_jwt_tokens(text)
        assert result == text

    # -----------------------------------------------------------------------
    # URL with credentials redaction
    # -----------------------------------------------------------------------

    def test_redact_url_with_credentials(self):
        f = self.pf()
        text = "http://user:pass@example.com/path"
        result = f.redact_urls_with_credentials(text)
        assert "[URL_CREDENTIALS]" in result
        assert "user:pass@" not in result

    def test_redact_https_url_with_credentials(self):
        f = self.pf()
        text = "https://admin:secret123@myhost.internal"
        result = f.redact_urls_with_credentials(text)
        assert "[URL_CREDENTIALS]" in result
        assert "admin:secret123" not in result

    def test_redact_url_with_special_chars_in_password(self):
        f = self.pf()
        text = "https://user:p%40ss!word@host.com:8080/api"
        result = f.redact_urls_with_credentials(text)
        assert "[URL_CREDENTIALS]" in result
        assert "user:p%40ss!word@" not in result

    def test_url_no_credentials_not_redacted(self):
        """URLs without embedded credentials should be left alone."""
        f = self.pf()
        text = "Visit https://example.com/page"
        result = f.redact_urls_with_credentials(text)
        assert result == text

    # -----------------------------------------------------------------------
    # IP address redaction (private ranges only)
    # -----------------------------------------------------------------------

    def test_redact_192_168_ip(self):
        f = self.pf()
        text = "Server at 192.168.1.100"
        result = f.redact_ip_addresses(text)
        assert "[IP]" in result
        assert "192.168.1.100" not in result

    def test_redact_10_ip(self):
        f = self.pf()
        text = "Internal: 10.0.0.50"
        result = f.redact_ip_addresses(text)
        assert "[IP]" in result
        assert "10.0.0.50" not in result

    def test_redact_172_range_ip(self):
        f = self.pf()
        text = "VLAN: 172.16.0.1 and 172.31.255.254"
        result = f.redact_ip_addresses(text)
        assert result.count("[IP]") == 2
        assert "172.16.0.1" not in result
        assert "172.31.255.254" not in result

    def test_public_ip_not_redacted(self):
        """Public IP addresses should NOT be redacted."""
        f = self.pf()
        text = "External: 8.8.8.8 or 203.0.113.50"
        result = f.redact_ip_addresses(text)
        assert result == text

    # -----------------------------------------------------------------------
    # Normal text passes through unchanged
    # -----------------------------------------------------------------------

    def test_normal_text_passes_through(self):
        f = self.pf()
        text = (
            "This is a normal paragraph of text with no sensitive information. "
            "It talks about general topics like programming, cooking, and travel. "
            "There are no API keys, emails, phone numbers, or IP addresses here. "
            "The quick brown fox jumps over the lazy dog."
        )
        result = f.filter_text(text)
        assert result[0] == text
        assert result[1] == []

    def test_empty_string_returns_empty(self):
        f = self.pf()
        result = f.filter_text("")
        assert result == ("", [])

    # -----------------------------------------------------------------------
    # Full pipeline via apply_privacy_filter
    # -----------------------------------------------------------------------

    def test_full_pipeline_redacts_all_types(self):
        text = (
            "Api key: sk-projABC123DEF456GHI\n"
            "Email: user@example.com\n"
            "Phone: +7-912-345-67-89\n"
            "URL: https://admin:secret@internal.host\n"
            "IP: 192.168.0.1\n"
            "JWT: eyJhbG.eyJzdWI.xMjM0\n"
        )
        cleaned, redactions = apply_privacy_filter(text)
        assert "[API_KEY]" in cleaned
        assert "[EMAIL]" in cleaned
        assert "[PHONE]" in cleaned
        assert "[URL_CREDENTIALS]" in cleaned
        assert "[IP]" in cleaned
        assert "[JWT]" in cleaned
        # Original values not present
        assert "sk-projABC123DEF456GHI" not in cleaned
        assert "user@example.com" not in cleaned
        assert "+7-912-345-67-89" not in cleaned
        assert "admin:secret@" not in cleaned
        assert "192.168.0.1" not in cleaned
        assert "eyJhbGci" not in cleaned
        # All redaction types present
        types = {r["type"] for r in redactions}
        assert types == {
            "api_key", "email", "phone", "url_credentials", "ip_address", "jwt"
        }
        # Each redaction has required keys
        for r in redactions:
            assert "type" in r
            assert "start" in r
            assert "end" in r
            assert "placeholder" in r

    # -----------------------------------------------------------------------
    # Toggle flags work independently
    # -----------------------------------------------------------------------

    def test_toggle_api_keys_off(self):
        f = self.pf(redact_api_keys=False)
        text = "Key: sk-projABC123DEF456GHI"
        cleaned, redactions = f.filter_text(text)
        assert "sk-projABC123DEF456GHI" in cleaned  # Not redacted
        assert cleaned == text
        assert all(r["type"] != "api_key" for r in redactions)

    def test_toggle_emails_off(self):
        f = self.pf(redact_emails=False)
        text = "Email: user@example.com"
        cleaned, redactions = f.filter_text(text)
        assert "user@example.com" in cleaned
        assert all(r["type"] != "email" for r in redactions)

    def test_toggle_phones_off(self):
        f = self.pf(redact_phones=False)
        text = "Phone: +79123456789"
        cleaned, redactions = f.filter_text(text)
        assert "+79123456789" in cleaned
        assert all(r["type"] != "phone" for r in redactions)

    def test_toggle_urls_off(self):
        """When url_credentials is off but email is on, pass@localhost is safe."""
        f = self.pf(redact_urls_with_credentials=False)
        text = "URL: https://user:pass@localhost"
        cleaned, redactions = f.filter_text(text)
        assert "user:pass@" in cleaned
        assert all(r["type"] != "url_credentials" for r in redactions)

    def test_toggle_ips_off(self):
        f = self.pf(redact_ip_addresses=False)
        text = "IP: 10.0.0.1"
        cleaned, redactions = f.filter_text(text)
        assert "10.0.0.1" in cleaned
        assert all(r["type"] != "ip_address" for r in redactions)

    def test_toggle_jwt_off(self):
        f = self.pf(redact_jwt_tokens=False)
        text = "JWT: eyJhbG.eyJzdWI.xMjM0"
        cleaned, redactions = f.filter_text(text)
        assert "eyJhbG.eyJzdWI.xMjM0" in cleaned
        assert all(r["type"] != "jwt" for r in redactions)

    def test_all_toggles_off_preserves_text(self):
        f = self.pf(
            redact_api_keys=False,
            redact_emails=False,
            redact_phones=False,
            redact_urls_with_credentials=False,
            redact_ip_addresses=False,
            redact_jwt_tokens=False,
        )
        text = (
            "sk-projABC123DEF456 user@example.com +79123456789 "
            "https://u:p@h 192.168.0.1 eyJh.eyJ.dkjf"
        )
        cleaned, redactions = f.filter_text(text)
        assert cleaned == text
        assert redactions == []

    # -----------------------------------------------------------------------
    # get_redaction_summary
    # -----------------------------------------------------------------------

    def test_redaction_summary_empty(self):
        assert get_redaction_summary([]) == "No sensitive data redacted."

    def test_redaction_summary_single_type(self):
        redactions = [
            {"type": "email", "start": 10, "end": 30, "placeholder": "[EMAIL]"},
        ]
        summary = get_redaction_summary(redactions)
        assert "1 email" in summary

    def test_redaction_summary_multiple_types(self):
        redactions = [
            {"type": "email", "start": 10, "end": 30, "placeholder": "[EMAIL]"},
            {"type": "email", "start": 50, "end": 70, "placeholder": "[EMAIL]"},
            {"type": "api_key", "start": 80, "end": 120, "placeholder": "[API_KEY]"},
            {"type": "phone", "start": 130, "end": 150, "placeholder": "[PHONE]"},
        ]
        summary = get_redaction_summary(redactions)
        assert "2 emails" in summary
        assert "1 API key" in summary
        assert "1 phone number" in summary
        assert summary.endswith("redacted.")
