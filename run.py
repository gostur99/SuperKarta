"""Запуск прототипа СуперКарта на Windows, Linux и macOS.

Делает всё сам: проверяет Python, создаёт .venv, ставит зависимости,
запускает сервер и открывает браузер. Только стандартная библиотека.

    python run.py     (или двойной клик по start.bat / ./run.sh)
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path

BASE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}"
IMPORTS = "import fastapi, uvicorn, httpx, numpy, PIL"


def _run(args: list[str], **kwargs) -> int:
    """Внешняя команда: stderr не роняет скрипт, возвращается код возврата."""
    try:
        return subprocess.run(args, cwd=BASE, **kwargs).returncode
    except OSError as exc:
        print(f"Не удалось запустить {args[0]}: {exc}")
        return 1


def _port_busy() -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=0.5):
            return True
    except OSError:
        return False


def _server_running() -> bool:
    """На порту отвечает именно СуперКарта, а не другая программа."""
    try:
        with urllib.request.urlopen(f"{URL}/api/health", timeout=1.0) as resp:
            return resp.status == 200 and json.loads(resp.read()).get("status") == "ok"
    except Exception:
        return False


def main() -> int:
    if sys.version_info < (3, 11):
        print("Нужен Python 3.11 или новее: https://www.python.org/downloads/")
        return 1

    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    venv_dir = BASE / ".venv"
    venv_py = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    if venv_py.exists() and _run([str(venv_py), "-c", "import sys"], **quiet) != 0:
        print("Окружение .venv не запускается на этой машине — пересоздаю…")
        shutil.rmtree(venv_dir, ignore_errors=True)

    if not venv_py.exists():
        print("Первый запуск: создаю окружение .venv…")
        if _run([sys.executable, "-m", "venv", str(venv_dir)]) != 0:
            print("Не удалось создать .venv (на Ubuntu/Debian нужен пакет python3-venv).")
            return 1

    if _run([str(venv_py), "-c", IMPORTS], **quiet) != 0:
        print("Устанавливаю зависимости (1–2 минуты, нужен интернет)…")
        args = [str(venv_py), "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                "-r", "requirements.txt"]
        if _run(args) != 0:
            print("Не удалось установить зависимости. Проверьте интернет и запустите снова.")
            return 1

    if _port_busy():
        if _server_running():
            print(f"Сервер уже запущен — открываю {URL}")
            webbrowser.open(URL)
            return 0
        print(f"Порт {PORT} занят другой программой. Закройте её и запустите снова.")
        return 1

    print(f"Запускаю СуперКарта: {URL}")
    print("Это окно не закрывайте; остановка — Ctrl+C.")
    timer = threading.Timer(2.0, webbrowser.open, args=(URL,))
    timer.daemon = True
    timer.start()
    return _run([str(venv_py), "-m", "uvicorn", "app:app", "--host", HOST, "--port", str(PORT)])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
