from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

_ASCII_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
    r"\u00ad\u034f\u061c\u115f\u1160\u180b-\u180e"
    r"\u200b-\u200f\u202a-\u202e\u2060-\u206f"
    r"\u3164\ufe00-\ufe0f\ufeff\uffa0\U000e0100-\U000e01ef]"
)


def strip_invisible(text: str) -> str:
    """Remove invisible Unicode format/control characters (Cc except \\t\\n\\r, Cf) and variation/joiner marks."""
    if text.isascii():
        if _ASCII_CONTROL_RE.search(text) is None:
            return text
        return _ASCII_CONTROL_RE.sub("", text)
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    if cleaned.isascii():
        return cleaned
    return "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")


def ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    try:
        return dt.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError("Timestamp is outside the representable UTC range.") from exc


class LeadState(str, Enum):
    """Finite state machine lifecycle for an inbound B2B prospect conversation."""

    NEW = "new"
    AWAITING_SERVICE = "awaiting_service"
    AWAITING_BUDGET = "awaiting_budget"
    HANDOFF_READY = "handoff_ready"
    SPAM_BLOCKED = "spam_blocked"
    SILENCED = "silenced"


class Intent(str, Enum):
    """Deterministic zero-token intent label extracted from an inbound message."""

    GREETING = "greeting"
    SERVICE_INQUIRY = "service_inquiry"
    BUDGET_PROVIDED = "budget_provided"
    HUMAN_ESCALATION = "human_escalation"
    COMPLAINT_OPTOUT = "complaint_optout"
    SPAM = "spam"
    UNKNOWN = "unknown"


class IncomingMessage(BaseModel):
    """Normalized inbound webhook event from WhatsApp, Telegram, or web chat."""

    channel: Literal["whatsapp", "telegram", "web"]
    sender_id: str = Field(min_length=2, max_length=80)
    message_id: str = Field(min_length=2, max_length=120)
    text: str = Field(min_length=1, max_length=2000)
    received_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("sender_id", "message_id")
    @classmethod
    def _check_non_blank_id(cls, value: str) -> str:
        stripped = strip_invisible(value).strip()
        if len(stripped) < 2:
            raise ValueError("Identifier must contain at least 2 non-whitespace characters.")
        return stripped

    @field_validator("text")
    @classmethod
    def _check_non_blank_text(cls, value: str) -> str:
        if not strip_invisible(value).strip():
            raise ValueError("text must not be blank.")
        return value

    @field_validator("received_at")
    @classmethod
    def _normalize_received_at(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class LeadSession(BaseModel):
    """Persisted per-(channel, sender_id) qualification state and captured slots."""

    sender_id: str
    channel: Literal["whatsapp", "telegram", "web"]
    lang: Literal["es", "en"] = "es"
    state: LeadState = LeadState.NEW
    service_need: str | None = None
    estimated_budget_eur: float | None = None
    urgent: bool = False
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("updated_at")
    @classmethod
    def _normalize_updated_at(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class HandoffPayload(BaseModel):
    """Structured ticket enqueued for a human engineer once a lead qualifies or escalates."""

    sender_id: str
    channel: str
    lang: str
    reason: Literal["qualified_lead", "human_requested", "complaint_optout"]
    service_need: str | None
    estimated_budget_eur: float | None
    urgent: bool


class WarmNudge(BaseModel):
    """Single-touch polite follow-up emitted for an idle unconverted lead."""

    channel: str
    sender_id: str
    lang: Literal["es", "en"]
    text: str


class BotTurnResult(BaseModel):
    """Outcome of handling one inbound webhook: updated session, outbound reply, and optional handoff."""

    duplicate: bool = False
    intent: Intent
    session: LeadSession
    reply_text: str | None
    handoff: HandoffPayload | None = None
