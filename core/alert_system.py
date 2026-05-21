"""Non-blocking Telegram alert delivery."""

from __future__ import annotations

import asyncio
import io
import threading
from datetime import datetime

import cv2


class AlertSystem:
    def __init__(self, token: str, chat_id: str, cooldown_seconds: int = 10):
        self.enabled = bool(token and chat_id)
        self.chat_id = chat_id
        self.cooldown_seconds = cooldown_seconds
        self.cooldowns: dict[str, datetime] = {}
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

        self.bot = None
        if self.enabled:
            try:
                from telegram import Bot

                self.bot = Bot(token=token)
            except Exception as exc:
                self.enabled = False
                print(f"[WARN] Telegram disabled: {exc}")

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def can_send(self, key: str) -> bool:
        now = datetime.now()
        last = self.cooldowns.get(key)
        if last is None or (now - last).total_seconds() >= self.cooldown_seconds:
            self.cooldowns[key] = now
            return True
        return False

    def send_alert(self, tipo: str, nombre: str | None, camara: str, frame=None) -> None:
        if not self.enabled or self.bot is None:
            return

        key = f"{tipo}:{nombre or 'desconocido'}:{camara}"
        if not self.can_send(key):
            return

        person = nombre or "Desconocido"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        message = (
            f"ALERTA - {tipo}\n"
            f"Camara: {camara}\n"
            f"Persona: {person}\n"
            f"Hora: {timestamp}"
        )
        asyncio.run_coroutine_threadsafe(
            self._send(message=message, frame=frame),
            self.loop,
        )

    async def _send(self, message: str, frame=None) -> None:
        await self.bot.send_message(chat_id=self.chat_id, text=message)
        if frame is None:
            return

        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            return

        photo = io.BytesIO(buffer.tobytes())
        photo.name = "captura.jpg"
        await self.bot.send_photo(chat_id=self.chat_id, photo=photo)

