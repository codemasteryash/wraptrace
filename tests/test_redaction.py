"""Local redaction.

The original secret must never come back out of the redactor. These tests assert
on the replacement and on the absence of the input secret.
"""

from __future__ import annotations

from app.tools.redaction import redact_text


def test_api_keys_and_tokens_are_removed() -> None:
    text = "key=sk-ant-api03-abcdefghijklmnop token=ghp_abcdefghijklmnopqrstuvwxyz0123456789"
    outcome = redact_text(text)

    assert "sk-ant-api03-abcdefghijklmnop" not in outcome.text
    assert "ghp_abcdefghijklmnopqrstuvwxyz0123456789" not in outcome.text
    assert "[REDACTED_API_KEY]" in outcome.text
    assert "[REDACTED_GH_TOKEN]" in outcome.text
    assert outcome.items_redacted == 2


def test_private_key_block_is_removed_whole() -> None:
    text = "before\n-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\nafter"
    outcome = redact_text(text)

    assert "MIIEowIBAAKCAQEA" not in outcome.text
    assert "[REDACTED_PRIVATE_KEY]" in outcome.text
    assert outcome.text.startswith("before")
    assert outcome.text.endswith("after")


def test_email_ip_and_home_path_are_removed() -> None:
    text = r"contact ops@example.com from 10.1.2.3 under C:\Users\alice\project"
    outcome = redact_text(text)

    assert "ops@example.com" not in outcome.text
    assert "10.1.2.3" not in outcome.text
    assert "alice" not in outcome.text
    assert "[REDACTED_EMAIL]" in outcome.text
    assert "[REDACTED_IP]" in outcome.text
    assert "[REDACTED_HOME]" in outcome.text


def test_bearer_token_is_removed() -> None:
    outcome = redact_text("Authorization: Bearer abcdefghijklmnopqrstuvwxyz")
    assert "abcdefghijklmnopqrstuvwxyz" not in outcome.text
    assert "Bearer [REDACTED_TOKEN]" in outcome.text


def test_diagnostic_environment_variables_survive() -> None:
    text = "CUDA_VISIBLE_DEVICES=0 NCCL_DEBUG=INFO OMP_NUM_THREADS=8"
    outcome = redact_text(text)
    assert outcome.text == text
    assert outcome.items_redacted == 0


def test_redaction_is_idempotent() -> None:
    once = redact_text("email ops@example.com")
    twice = redact_text(once.text)
    assert twice.text == once.text
    assert twice.items_redacted == 0


def test_outcome_reports_kinds_not_values() -> None:
    outcome = redact_text("ops@example.com")
    payload = outcome.as_dict()
    assert payload["items_redacted"] == 1
    assert payload["redacted_spans"][0]["kind"] == "email"
    assert "ops@example.com" not in str(payload)
