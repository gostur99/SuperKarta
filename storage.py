"""Постоянное хранилище личного кабинета: SQLite + файлы артефактов.

Схема гибридная:
  * `data/supermapa.db` — пользователи, сессии, настройки, калибровка,
    пресеты, метаданные и JSON сохранённых расчётов;
  * `data/runs/<run_id>/` — PNG-артефакты (POC, контуры, срезы, поверхности).

Сохранённый расчёт неизменяем: в нём лежит снимок запроса, итоговых
параметров, версии алгоритма и полного ответа API. Старые результаты не
пересчитываются при изменении кода, погоды или настроек аккаунта.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import json
import re
import secrets
import shutil
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import config

SESSION_COOKIE = "sm_session"
SESSION_DAYS = 30
PBKDF2_ITERATIONS = 210_000
USERNAME_RE = re.compile(r"^[A-Za-z0-9А-Яа-яЁё_.-]{3,32}$")
ARTIFACT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_initialized: set[str] = set()


class StorageError(ValueError):
    """Ошибка валидации или конфликта в хранилище."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _db_path() -> Path:
    return Path(config.DATA_DIR) / "supermapa.db"


def _runs_dir() -> Path:
    return Path(config.DATA_DIR) / "runs"


def _connect() -> sqlite3.Connection:
    data_dir = Path(config.DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    _runs_dir().mkdir(parents=True, exist_ok=True)
    path = _db_path()
    fresh = not path.exists()
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.DatabaseError:
        pass
    key = str(path.resolve())
    if key not in _initialized or fresh:
        existed = int(conn.execute("PRAGMA user_version").fetchone()[0]) > 0
        _migrate(conn)
        if not existed:
            _seed_demo(conn)
        _initialized.add(key)
    return conn


def _seed_demo(conn: sqlite3.Connection) -> None:
    """Создать стартовый аккаунт с известными данными (только для новой БД)."""
    username = (getattr(config, "DEMO_USERNAME", "") or "").strip()
    password = getattr(config, "DEMO_PASSWORD", "") or ""
    if not username or not password:
        return
    now = _now()
    try:
        cur = conn.execute(
            "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
            (username, _hash_password(password), now),
        )
    except sqlite3.IntegrityError:
        return
    user_id = int(cur.lastrowid)
    settings = dict(getattr(config, "DEMO_SETTINGS", {}) or {})
    conn.execute(
        "INSERT INTO user_settings(user_id, settings_json, active_params_json, updated_at) "
        "VALUES (?, ?, '{}', ?)",
        (user_id, json.dumps(settings, ensure_ascii=False), now),
    )
    conn.execute(
        "INSERT INTO calibration_presets(user_id, name, params_json, created_at, updated_at) "
        "VALUES (?, ?, '{}', ?, ?)",
        (user_id, "Базовый", now, now),
    )
    conn.commit()


def _migrate(conn: sqlite3.Connection) -> None:
    """Additive-миграции через PRAGMA user_version."""
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if version < 1:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS user_settings (
                user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                settings_json TEXT NOT NULL DEFAULT '{}',
                active_params_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS calibration_presets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                params_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, name)
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                request_json TEXT NOT NULL,
                response_json TEXT NOT NULL,
                model_params_json TEXT NOT NULL DEFAULT '{}',
                algorithm_version TEXT NOT NULL DEFAULT '',
                params_hash TEXT NOT NULL DEFAULT '',
                artifacts_json TEXT NOT NULL DEFAULT '[]',
                summary_json TEXT NOT NULL DEFAULT '{}',
                source_run_id TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_runs_user_created
                ON runs(user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
            PRAGMA user_version = 1;
            """
        )
        conn.commit()


# --------------------------------------------------------------------------
# Пароли и сессии
# --------------------------------------------------------------------------
def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS, dklen=32)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt_hex, digest_hex = stored.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters), dklen=32
        )
        return hmac.compare_digest(digest.hex(), digest_hex)
    except Exception:
        return False


def _check_username(username: str) -> str:
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise StorageError("Логин: 3–32 символа, буквы, цифры, точка, дефис или подчёркивание")
    return username


def _check_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < 6:
        raise StorageError("Пароль должен быть не короче 6 символов")
    if len(password) > 200:
        raise StorageError("Пароль слишком длинный")
    return password


def _public_user(row: sqlite3.Row | dict) -> dict:
    return {"id": int(row["id"]), "username": str(row["username"]), "created_at": str(row["created_at"])}


def create_user(username: str, password: str) -> dict:
    username = _check_username(username)
    password = _check_password(password)
    now = _now()
    with _connect() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, _hash_password(password), now),
            )
        except sqlite3.IntegrityError as exc:
            raise StorageError("Пользователь с таким логином уже существует") from exc
        user_id = int(cur.lastrowid)
        conn.execute(
            "INSERT INTO user_settings(user_id, settings_json, active_params_json, updated_at) "
            "VALUES (?, '{}', '{}', ?)",
            (user_id, now),
        )
        conn.commit()
        row = conn.execute("SELECT id, username, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
    return _public_user(row)


def authenticate(username: str, password: str) -> dict | None:
    username = (username or "").strip()
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, created_at FROM users WHERE username = ? COLLATE NOCASE",
            (username,),
        ).fetchone()
    if row is None or not _verify_password(password or "", row["password_hash"]):
        return None
    return _public_user(row)


def change_password(user_id: int, old_password: str, new_password: str) -> None:
    new_password = _check_password(new_password)
    with _connect() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None or not _verify_password(old_password or "", row["password_hash"]):
            raise StorageError("Неверный текущий пароль")
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (_hash_password(new_password), user_id),
        )
        conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
        conn.commit()


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=SESSION_DAYS)
    with _connect() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(timespec="seconds"),))
        conn.execute(
            "INSERT INTO sessions(token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (token_hash, user_id, now.isoformat(timespec="seconds"), expires.isoformat(timespec="seconds")),
        )
        conn.commit()
    return token


def user_by_session(token: str | None) -> dict | None:
    if not token:
        return None
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = _now()
    with _connect() as conn:
        row = conn.execute(
            "SELECT u.id, u.username, u.created_at FROM sessions s "
            "JOIN users u ON u.id = s.user_id WHERE s.token_hash = ? AND s.expires_at > ?",
            (token_hash, now),
        ).fetchone()
    return None if row is None else _public_user(row)


def delete_session(token: str | None) -> None:
    if not token:
        return
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with _connect() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
        conn.commit()


# --------------------------------------------------------------------------
# Настройки, калибровка, пресеты
# --------------------------------------------------------------------------
def get_settings(user_id: int) -> dict:
    with _connect() as conn:
        row = conn.execute(
            "SELECT settings_json, active_params_json FROM user_settings WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    if row is None:
        return {"settings": {}, "active_params": {}}
    return {
        "settings": json.loads(row["settings_json"] or "{}"),
        "active_params": json.loads(row["active_params_json"] or "{}"),
    }


def set_settings(user_id: int, settings: dict) -> dict:
    if not isinstance(settings, dict):
        raise StorageError("settings: ожидается объект")
    raw = json.dumps(settings, ensure_ascii=False)
    if len(raw) > 100_000:
        raise StorageError("settings: слишком большой объект")
    with _connect() as conn:
        conn.execute(
            "UPDATE user_settings SET settings_json = ?, updated_at = ? WHERE user_id = ?",
            (raw, _now(), user_id),
        )
        conn.commit()
    return get_settings(user_id)


def set_active_params(user_id: int, overrides: dict[str, float]) -> dict:
    raw = json.dumps(overrides, ensure_ascii=False, sort_keys=True)
    with _connect() as conn:
        conn.execute(
            "UPDATE user_settings SET active_params_json = ?, updated_at = ? WHERE user_id = ?",
            (raw, _now(), user_id),
        )
        conn.commit()
    return get_settings(user_id)


def _preset_row(row: sqlite3.Row) -> dict:
    return {
        "id": int(row["id"]),
        "name": str(row["name"]),
        "overrides": json.loads(row["params_json"] or "{}"),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def list_presets(user_id: int) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM calibration_presets WHERE user_id = ? ORDER BY name COLLATE NOCASE",
            (user_id,),
        ).fetchall()
    return [_preset_row(r) for r in rows]


def create_preset(user_id: int, name: str, overrides: dict[str, float]) -> dict:
    name = (name or "").strip()
    if not name or len(name) > 80:
        raise StorageError("Название пресета: 1–80 символов")
    now = _now()
    with _connect() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO calibration_presets(user_id, name, params_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, name, json.dumps(overrides, ensure_ascii=False, sort_keys=True), now, now),
            )
        except sqlite3.IntegrityError as exc:
            raise StorageError("Пресет с таким названием уже существует") from exc
        conn.commit()
        row = conn.execute("SELECT * FROM calibration_presets WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _preset_row(row)


def update_preset(user_id: int, preset_id: int, *, name: str | None = None,
                  overrides: dict[str, float] | None = None) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM calibration_presets WHERE id = ? AND user_id = ?",
            (preset_id, user_id),
        ).fetchone()
        if row is None:
            return None
        new_name = str(row["name"]) if name is None else (name or "").strip()
        if not new_name or len(new_name) > 80:
            raise StorageError("Название пресета: 1–80 символов")
        new_params = row["params_json"] if overrides is None else json.dumps(
            overrides, ensure_ascii=False, sort_keys=True
        )
        try:
            conn.execute(
                "UPDATE calibration_presets SET name = ?, params_json = ?, updated_at = ? "
                "WHERE id = ? AND user_id = ?",
                (new_name, new_params, _now(), preset_id, user_id),
            )
        except sqlite3.IntegrityError as exc:
            raise StorageError("Пресет с таким названием уже существует") from exc
        conn.commit()
        row = conn.execute("SELECT * FROM calibration_presets WHERE id = ?", (preset_id,)).fetchone()
    return _preset_row(row)


def delete_preset(user_id: int, preset_id: int) -> bool:
    with _connect() as conn:
        cur = conn.execute(
            "DELETE FROM calibration_presets WHERE id = ? AND user_id = ?",
            (preset_id, user_id),
        )
        conn.commit()
    return cur.rowcount > 0


# --------------------------------------------------------------------------
# Сохранённые расчёты
# --------------------------------------------------------------------------
def _write_data_url(data_url: str, path: Path) -> None:
    if not isinstance(data_url, str) or "," not in data_url:
        raise StorageError("артефакт не является data URL")
    payload = data_url.split(",", 1)[1]
    path.write_bytes(base64.b64decode(payload))


def _artifact_url(run_id: str, name: str) -> str:
    return f"/api/runs/{run_id}/artifact/{name}"


def _prepare_response(run_id: str, response: dict, run_dir: Path) -> tuple[dict, list[str]]:
    stored = copy.deepcopy(response)
    artifacts: list[str] = []

    def store(data_url: str, filename: str) -> str:
        _write_data_url(data_url, run_dir / filename)
        artifacts.append(filename)
        return _artifact_url(run_id, filename)

    overlay = stored.get("overlay")
    if isinstance(overlay, dict):
        if overlay.get("data_url"):
            overlay["data_url"] = store(overlay["data_url"], "overlay_fill.png")
        if overlay.get("contour_data_url"):
            overlay["contour_data_url"] = store(overlay["contour_data_url"], "overlay_contours.png")
        surface_url = overlay.get("surface_url")
        if isinstance(surface_url, str) and surface_url.startswith("/api/overlay/"):
            src = Path(config.CACHE_DIR) / "overlays" / surface_url.rsplit("/", 1)[-1]
            if src.is_file():
                shutil.copyfile(src, run_dir / "surface.png")
                artifacts.append("surface.png")
                overlay["surface_url"] = _artifact_url(run_id, "surface.png")

    for i, item in enumerate(stored.get("snapshots") or []):
        if not isinstance(item, dict):
            continue
        if item.get("data_url"):
            item["data_url"] = store(item["data_url"], f"snap_{i:02d}_fill.png")
        if item.get("contour_data_url"):
            item["contour_data_url"] = store(item["contour_data_url"], f"snap_{i:02d}_contours.png")
    return stored, artifacts


def _summary_from_row(row: sqlite3.Row) -> dict:
    summary = json.loads(row["summary_json"] or "{}")
    return {
        "id": str(row["id"]),
        "title": str(row["title"]),
        "notes": str(row["notes"]),
        "tags": json.loads(row["tags_json"] or "[]"),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
        "lat": summary.get("lat"),
        "lon": summary.get("lon"),
        "t_hours": summary.get("t_hours"),
        "radius_km": summary.get("radius_km"),
        "grid": summary.get("grid"),
        "n_particles": summary.get("n_particles"),
        "weather_mode": summary.get("weather_mode"),
        "weather_source": summary.get("weather_source"),
        "algorithm_version": str(row["algorithm_version"]),
        "params_hash": str(row["params_hash"]),
        "metrics": summary.get("metrics", {}),
    }


def save_run(user_id: int, request: dict, response: dict) -> dict:
    run_id = uuid.uuid4().hex
    run_dir = _runs_dir() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        stored, artifacts = _prepare_response(run_id, response, run_dir)
        params = response.get("params") or {}
        mp = params.get("model_params") or {}
        lat = float(params.get("lat", request.get("lat", 0.0)))
        lon = float(params.get("lon", request.get("lon", 0.0)))
        t_hours = float(params.get("t_hours", request.get("t_hours", 0.0)))
        title = str(request.get("run_title") or "").strip()
        if not title:
            title = f"{lat:.4f}, {lon:.4f} · {t_hours:g} ч"
        if len(title) > 200:
            title = title[:200]
        now = _now()
        summary = {
            "lat": lat, "lon": lon, "t_hours": t_hours,
            "radius_km": params.get("radius_km"),
            "grid": params.get("grid"),
            "n_particles": params.get("n_particles"),
            "weather_mode": params.get("weather_mode"),
            "weather_source": params.get("weather_source"),
            "metrics": {
                k: (response.get("metrics") or {}).get(k)
                for k in ("r50_km", "r90_km", "r99_km", "area90_km2",
                          "settlement_mass", "start_settlement_mass", "absorbed_particles")
            },
        }
        with _connect() as conn:
            conn.execute(
                "INSERT INTO runs(id, user_id, title, notes, tags_json, created_at, updated_at, "
                "request_json, response_json, model_params_json, algorithm_version, params_hash, "
                "artifacts_json, summary_json, source_run_id) "
                "VALUES (?, ?, ?, '', '[]', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id, user_id, title, now, now,
                    json.dumps(request, ensure_ascii=False),
                    json.dumps(stored, ensure_ascii=False),
                    json.dumps(mp, ensure_ascii=False, sort_keys=True),
                    str(mp.get("algorithm_version", "")),
                    str(mp.get("params_hash", "")),
                    json.dumps(artifacts, ensure_ascii=False),
                    json.dumps(summary, ensure_ascii=False),
                    request.get("source_run_id"),
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return _summary_from_row(row)
    except Exception:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise


def list_runs(user_id: int, *, search: str = "", limit: int = 100, offset: int = 0) -> list[dict]:
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    q = (search or "").strip()
    sql = "SELECT * FROM runs WHERE user_id = ?"
    args: list[Any] = [user_id]
    if q:
        like = f"%{q}%"
        sql += " AND (title LIKE ? OR notes LIKE ? OR tags_json LIKE ? OR summary_json LIKE ?)"
        args.extend([like, like, like, like])
    sql += " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
    args.extend([limit, offset])
    with _connect() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [_summary_from_row(r) for r in rows]


def get_run(user_id: int, run_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM runs WHERE id = ? AND user_id = ?", (run_id, user_id)
        ).fetchone()
    if row is None:
        return None
    return {
        "run": _summary_from_row(row),
        "request": json.loads(row["request_json"] or "{}"),
        "response": json.loads(row["response_json"] or "{}"),
        "model_params": json.loads(row["model_params_json"] or "{}"),
        "algorithm_version": str(row["algorithm_version"]),
        "params_hash": str(row["params_hash"]),
        "artifacts": json.loads(row["artifacts_json"] or "[]"),
        "source_run_id": row["source_run_id"],
    }


def _clean_tags(tags: Any) -> list[str]:
    if tags is None:
        return []
    if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
        raise StorageError("tags: ожидается список строк")
    out: list[str] = []
    for t in tags:
        t = t.strip()
        if t and t not in out:
            if len(t) > 40:
                raise StorageError("tags: длина тега до 40 символов")
            out.append(t)
    if len(out) > 30:
        raise StorageError("tags: не более 30 тегов")
    return out


def update_run(user_id: int, run_id: str, *, title: str | None = None,
               notes: str | None = None, tags: Any = None) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM runs WHERE id = ? AND user_id = ?", (run_id, user_id)
        ).fetchone()
        if row is None:
            return None
        new_title = str(row["title"]) if title is None else (title or "").strip()
        if not new_title or len(new_title) > 200:
            raise StorageError("Название: 1–200 символов")
        new_notes = str(row["notes"]) if notes is None else str(notes)
        if len(new_notes) > 10_000:
            raise StorageError("Заметка слишком длинная (до 10 000 символов)")
        new_tags = json.loads(row["tags_json"] or "[]") if tags is None else _clean_tags(tags)
        conn.execute(
            "UPDATE runs SET title = ?, notes = ?, tags_json = ?, updated_at = ? "
            "WHERE id = ? AND user_id = ?",
            (new_title, new_notes, json.dumps(new_tags, ensure_ascii=False), _now(), run_id, user_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return _summary_from_row(row)


def delete_run(user_id: int, run_id: str) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM runs WHERE id = ? AND user_id = ?", (run_id, user_id))
        conn.commit()
    if cur.rowcount > 0:
        shutil.rmtree(_runs_dir() / run_id, ignore_errors=True)
        return True
    return False


def artifact_path(user_id: int, run_id: str, name: str) -> Path | None:
    if not ARTIFACT_RE.match(name or "") or ".." in name:
        return None
    with _connect() as conn:
        row = conn.execute(
            "SELECT artifacts_json FROM runs WHERE id = ? AND user_id = ?", (run_id, user_id)
        ).fetchone()
    if row is None:
        return None
    artifacts = json.loads(row["artifacts_json"] or "[]")
    if name not in artifacts:
        return None
    path = _runs_dir() / run_id / name
    return path if path.is_file() else None
