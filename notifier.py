"""
Optional Discord Webhook Alert Engine for Paper & Live Incubation Events.
Stores webhook URL strictly in local `.env` (never committed to git) and dispatches non-blocking HTTP alerts.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import requests

import config


class DiscordNotifier:
    def __init__(self, webhook_url: Optional[str] = None) -> None:
        self.webhook_url = (webhook_url if webhook_url is not None else config.DISCORD_WEBHOOK_URL).strip()

    @property
    def is_configured(self) -> bool:
        return self.webhook_url.startswith("https://discord.com/api/webhooks/") or self.webhook_url.startswith(
            "https://discordapp.com/api/webhooks/"
        )

    def masked_url(self) -> str:
        if not self.webhook_url:
            return ""
        if len(self.webhook_url) <= 36:
            return "***"
        return self.webhook_url[:34] + "..." + self.webhook_url[-6:]

    def save_webhook_url(self, new_url: str, env_file: Path = config.ENV_FILE) -> bool:
        cleaned = (new_url or "").strip()
        if cleaned and not (
            cleaned.startswith("https://discord.com/api/webhooks/")
            or cleaned.startswith("https://discordapp.com/api/webhooks/")
        ):
            return False

        self.webhook_url = cleaned
        lines: list[str] = []
        found = False
        if env_file.exists():
            for raw in env_file.read_text(encoding="utf-8").splitlines():
                if raw.strip().startswith("DISCORD_WEBHOOK_URL="):
                    lines.append(f"DISCORD_WEBHOOK_URL={cleaned}")
                    found = True
                else:
                    lines.append(raw)
        if not found:
            lines.append(f"DISCORD_WEBHOOK_URL={cleaned}")
        env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return True

    def send_sync(self, title: str, message: str) -> tuple[bool, str]:
        if not self.is_configured:
            return False, "No valid Discord webhook URL configured."
        payload = {
            "username": "Paper Trading Desk",
            "content": f"**{title}**\n{message}",
        }
        try:
            resp = requests.post(self.webhook_url, json=payload, timeout=6)
            if 200 <= resp.status_code < 300:
                return True, "Sent"
            return False, f"Discord returned HTTP {resp.status_code}"
        except Exception as exc:
            return False, str(exc)

    def notify_async(self, title: str, message: str) -> None:
        if not self.is_configured:
            return
        threading.Thread(target=self.send_sync, args=(title, message), daemon=True).start()
