"""Точка входа автономного SuperKarta.exe (сборка PyInstaller).

Запускает uvicorn с приложением app:app, открывает браузер и работает без
установленного Python и без .venv. Данные и кэш создаются рядом с exe.
"""
from __future__ import annotations

import json
import socket
import sys
import threading
import urllib.request
import webbrowser

HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}"


def _port_busy() -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=0.5):
            return True
    except OSError:
        return False


def _server_running() -> bool:
    try:
        with urllib.request.urlopen(f"{URL}/api/health", timeout=1.0) as resp:
            return resp.status == 200 and json.loads(resp.read()).get("status") == "ok"
    except Exception:
        return False


def _pause_if_console() -> None:
    """Не дать окну закрыться сразу при ошибке запуска двойным кликом."""
    try:
        if sys.stdin and sys.stdin.isatty():
            input("Нажмите Enter, чтобы закрыть окно…")
    except Exception:
        pass


def main() -> int:
    if _port_busy():
        if _server_running():
            print(f"Сервер уже запущен — открываю {URL}")
            webbrowser.open(URL)
            return 0
        print(f"Порт {PORT} занят другой программой. Закройте её и запустите снова.")
        _pause_if_console()
        return 1

    try:
        import app
        import uvicorn
    except Exception as exc:  # pragma: no cover - защита от неполной сборки
        print(f"Ошибка загрузки приложения: {exc}")
        _pause_if_console()
        return 1

    print(f"Запускаю СуперКарту: {URL}")
    print("Это окно не закрывайте; остановка — Ctrl+C.")
    timer = threading.Timer(2.0, webbrowser.open, args=(URL,))
    timer.daemon = True
    timer.start()
    try:
        uvicorn.run(app.app, host=HOST, port=PORT, log_level="warning")
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"Ошибка сервера: {exc}")
        _pause_if_console()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
