"""
Where alerts and scheduled reports are sent, besides the dashboard (which always gets them): Telegram, email, WhatsApp.

Each channel is set up only in the backend's environment (Backend/.env), never through the API:

  telegram   TELEGRAM_BOT_TOKEN (from @BotFather), TELEGRAM_CHAT_ID (your chat with the bot, or a group)
  email      SMTP_HOST, SMTP_PORT (587 STARTTLS, 465 SSL), SMTP_USER, SMTP_PASSWORD, SMTP_FROM (default SMTP_USER),
             ALERT_EMAIL_TO (one or more addresses, comma-separated)
  whatsapp   Twilio: TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_WHATSAPP_FROM (the Twilio WhatsApp number),
             ALERT_WHATSAPP_TO (your number with country code, e.g. +9198...)

Settings are read on every send, so a changed .env needs only a restart of the backend. A channel that is not set up
is reported as "not set up" (never an error); a failed send says why, without any secret.
"""

from __future__ import annotations

import asyncio
import logging
import os
import smtplib
import ssl
from email.message import EmailMessage
from typing import Callable, Dict, List, Optional

import httpx

logger = logging.getLogger("notify")

CHANNELS = ("telegram", "email", "whatsapp")
NEEDS = {
    "telegram": ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"],
    "email": ["SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_TO"],
    "whatsapp": ["TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_WHATSAPP_FROM", "ALERT_WHATSAPP_TO"],
}
LIMITS = {"telegram": 4000, "whatsapp": 1500}  # Telegram allows 4096 characters, a Twilio WhatsApp message 1600
TELEGRAM_API = "https://api.telegram.org"
TWILIO_API = "https://api.twilio.com"


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


def _mask_email(a: str) -> str:
    user, _, domain = a.partition("@")
    return f"{user[:1]}***@{domain}" if domain else "***"


def _mask_tail(s: str, keep: int = 4) -> str:
    return ("*" * max(0, len(s) - keep)) + s[-keep:] if len(s) > keep else "***"


def clip(text: str, limit: int, more: str = "") -> str:
    if len(text) <= limit:
        return text
    tail = f"\n… {more}" if more else "\n…"
    return text[: max(0, limit - len(tail))].rstrip() + tail


class Notifier:
    def __init__(self, transport: Optional[httpx.AsyncBaseTransport] = None, smtp_factory: Optional[Callable[..., smtplib.SMTP]] = None) -> None:
        self._transport = transport
        self._smtp_factory = smtp_factory

    # --- set-up -------------------------------------------------------------------------------------------------

    def ready(self, channel: str) -> bool:
        return channel in NEEDS and all(_env(n) for n in NEEDS[channel])

    def describe(self) -> Dict[str, dict]:
        """Each channel: set up or not, what is missing (names only), and where it goes (masked)."""
        out: Dict[str, dict] = {"app": {"ready": True, "to": "this dashboard"}}
        for ch in CHANNELS:
            missing = [n for n in NEEDS[ch] if not _env(n)]
            to = None
            if not missing:
                if ch == "telegram":
                    to = f"chat {_mask_tail(_env('TELEGRAM_CHAT_ID'), 3)}"
                elif ch == "email":
                    to = ", ".join(_mask_email(a.strip()) for a in _env("ALERT_EMAIL_TO").split(",") if a.strip())
                else:
                    to = _mask_tail(_env("ALERT_WHATSAPP_TO"))
            out[ch] = {"ready": not missing, "missing": missing, "to": to}
        return out

    # --- sending ------------------------------------------------------------------------------------------------

    async def send(self, title: str, body: str, channels: List[str], link: Optional[str] = None) -> Dict[str, str]:
        """Sends to every wanted channel at once: {channel: sent | not set up | failed: why}."""
        wanted = [c for c in dict.fromkeys(channels) if c in CHANNELS]
        link = link or None

        async def one(ch: str) -> str:
            if not self.ready(ch):
                return "not set up"
            try:
                if ch == "telegram":
                    await self._telegram(title, body, link)
                elif ch == "email":
                    await self._email(title, body, link)
                else:
                    await self._whatsapp(title, body, link)
                return "sent"
            except Exception as exc:  # noqa: BLE001 - reported per channel; the others still go
                why = str(exc)[:200] or type(exc).__name__
                logger.warning("%s send failed: %s", ch, why)
                return f"failed: {why}"

        results = await asyncio.gather(*(one(c) for c in wanted))
        return dict(zip(wanted, results))

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=20, transport=self._transport)

    async def _telegram(self, title: str, body: str, link: Optional[str]) -> None:
        text = clip(f"{title}\n\n{body}".strip(), LIMITS["telegram"], f"full text: {link}" if link else "full text in the dashboard")
        if link and link not in text:
            text = clip(f"{text}\n\n{link}", LIMITS["telegram"])
        async with self._client() as c:
            r = await c.post(
                f"{TELEGRAM_API}/bot{_env('TELEGRAM_BOT_TOKEN')}/sendMessage",
                json={"chat_id": _env("TELEGRAM_CHAT_ID"), "text": text, "disable_web_page_preview": True},
            )
        if r.status_code != 200:
            try:
                why = r.json().get("description") or r.text[:200]
            except ValueError:
                why = r.text[:200]
            hint = " (check TELEGRAM_BOT_TOKEN)" if r.status_code in (401, 404) else " (send /start to the bot first, and check TELEGRAM_CHAT_ID)" if r.status_code in (400, 403) else ""
            raise RuntimeError(f"Telegram {r.status_code}: {why}{hint}")

    async def _whatsapp(self, title: str, body: str, link: Optional[str]) -> None:
        text = clip(f"*{title}*\n\n{body}".strip(), LIMITS["whatsapp"], f"full text: {link}" if link else "full text in the dashboard")
        sid = _env("TWILIO_ACCOUNT_SID")
        frm, to = _env("TWILIO_WHATSAPP_FROM"), _env("ALERT_WHATSAPP_TO")
        frm = frm if frm.startswith("whatsapp:") else f"whatsapp:{frm}"
        to = to if to.startswith("whatsapp:") else f"whatsapp:{to}"
        async with self._client() as c:
            r = await c.post(
                f"{TWILIO_API}/2010-04-01/Accounts/{sid}/Messages.json",
                data={"From": frm, "To": to, "Body": text},
                auth=(sid, _env("TWILIO_AUTH_TOKEN")),
            )
        if r.status_code >= 300:
            try:
                why = r.json().get("message") or r.text[:200]
            except ValueError:
                why = r.text[:200]
            hint = " (check TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN)" if r.status_code == 401 else ""
            raise RuntimeError(f"Twilio {r.status_code}: {why}{hint}")

    async def _email(self, title: str, body: str, link: Optional[str]) -> None:
        msg = EmailMessage()
        msg["Subject"] = title
        msg["From"] = _env("SMTP_FROM") or _env("SMTP_USER")
        msg["To"] = ", ".join(a.strip() for a in _env("ALERT_EMAIL_TO").split(",") if a.strip())
        msg.set_content(body + (f"\n\n{link}" if link else "") + "\n\n-- Market Intelligence (paper trading only; research, not investment advice)")
        await asyncio.to_thread(self._smtp_send, msg)

    def _smtp_send(self, msg: EmailMessage) -> None:
        host = _env("SMTP_HOST")
        try:
            port = int(_env("SMTP_PORT") or 587)
        except ValueError:
            port = 587
        use_ssl = port == 465 or _env("SMTP_SSL").lower() in ("1", "on", "true", "yes")
        factory = self._smtp_factory
        ctx = ssl.create_default_context()
        try:
            if factory is not None:
                server = factory(host, port)
            elif use_ssl:
                server = smtplib.SMTP_SSL(host, port, timeout=20, context=ctx)
            else:
                server = smtplib.SMTP(host, port, timeout=20)
            with server:
                if not use_ssl and factory is None:
                    server.starttls(context=ctx)
                server.login(_env("SMTP_USER"), _env("SMTP_PASSWORD"))
                server.send_message(msg)
        except smtplib.SMTPAuthenticationError as exc:
            raise RuntimeError("the mail server refused the sign-in (check SMTP_USER / SMTP_PASSWORD; Gmail needs an app password)") from exc
        except (smtplib.SMTPException, OSError) as exc:
            raise RuntimeError(f"email could not be sent ({type(exc).__name__}: {str(exc)[:120]})") from exc
