from __future__ import annotations

import os

import requests


def send_alert(message: str) -> str:
    """Send an explicitly enabled Telegram or Discord notification."""
    if os.getenv("ENABLE_ALERTS", "").lower() != "true":
        return "Alerts are disabled; set ENABLE_ALERTS=true to send."

    channel = os.getenv("ALERT_CHANNEL", "").lower()
    if channel == "telegram":
        token = os.getenv("TELEGRAM_BOT_TOKEN")
        chat_id = os.getenv("TELEGRAM_CHAT_ID")
        if not token or not chat_id:
            raise ValueError("Telegram requires TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.")
        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message},
            timeout=15,
        )
    elif channel == "discord":
        webhook = os.getenv("DISCORD_WEBHOOK_URL")
        if not webhook:
            raise ValueError("Discord requires DISCORD_WEBHOOK_URL.")
        response = requests.post(webhook, json={"content": message}, timeout=15)
    else:
        raise ValueError("ALERT_CHANNEL must be 'telegram' or 'discord'.")

    response.raise_for_status()
    return "Alert sent."
