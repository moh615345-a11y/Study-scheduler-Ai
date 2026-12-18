"""
database.py
Dual-Backend Persistence Layer:
- Cloud PostgreSQL via Supabase (DATABASE_URL in .env or environment variables)
- Automatic Local SQLite fallback (scheduler.db) when DATABASE_URL is not configured

Includes PBKDF2-HMAC-SHA256 authentication, expiring sessions, subjects,
analyzed lectures, study logs, saved schedules, and 3 pre-seeded 7-day demo accounts.
"""

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "scheduler.db")


def _read_env_var(key: str) -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    env_path = os.path.join(BASE_DIR, ".env")
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as ef:
                for line in ef:
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    if stripped.startswith(f"{key}="):
                        return stripped.split("=", 1)[1].strip().strip('"').strip("'")
        except OSError:
            pass
    return ""


def _load_database_url() -> str:
    return _read_env_var("DATABASE_URL")


def _normalize_pg_url(url: str) -> str:
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://"):]
    return url


def _is_postgres() -> bool:
    url = _load_database_url()
    if not url or "@HOST:" in url or "USER:PASSWORD@" in url or "[YOUR-PASSWORD]" in url:
        return False
    return url.startswith("postgres://") or url.startswith("postgresql://")


def get_db_backend() -> str:
    return "postgresql (supabase)" if _is_postgres() else "sqlite (local)"


def is_cloud_db() -> bool:
    return _is_postgres()


def _q(sql: str) -> str:
    return sql.replace("?", "%s") if _is_postgres() else sql


def get_connection(db_path: str = DB_PATH) -> Any:
    if _is_postgres():
        pg_url = _normalize_pg_url(_load_database_url())
        if "sslmode=" not in pg_url and "localhost" not in pg_url and "127.0.0.1" not in pg_url:
            sep = "&" if "?" in pg_url else "?"
            pg_url = f"{pg_url}{sep}sslmode=require"
        try:
            import psycopg
            from psycopg.rows import dict_row
            return psycopg.connect(pg_url, row_factory=dict_row, connect_timeout=10)
        except ImportError:
            try:
                import psycopg2
                from psycopg2.extras import RealDictCursor
                return psycopg2.connect(pg_url, cursor_factory=RealDictCursor, connect_timeout=10)
            except ImportError as exc:
                raise RuntimeError(
                    "DATABASE_URL is configured for Supabase PostgreSQL, but neither "
                    "'psycopg[binary]' nor 'psycopg2-binary' is installed. "
                    "Run: pip install -r requirements.txt"
                ) from exc
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _insert_row(cur: Any, sql: str, params: Tuple[Any, ...]) -> int:
    if _is_postgres():
        cur.execute(_q(sql) + " RETURNING id", params)
        row = cur.fetchone()
        return int(row["id"])
    cur.execute(sql, params)
    return int(cur.lastrowid)


def init_db(db_path: str = DB_PATH) -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()
    pk = "SERIAL PRIMARY KEY" if _is_postgres() else "INTEGER PRIMARY KEY AUTOINCREMENT"

    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS users (
            id {pk},
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TEXT NOT NULL,
            onboarding_required INTEGER NOT NULL DEFAULT 0
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """
    )

    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS study_logs (
            id {pk},
            user_id INTEGER NOT NULL,
            log_date TEXT NOT NULL,
            time_of_day TEXT NOT NULL,
            energy_level TEXT NOT NULL,
            task_difficulty TEXT NOT NULL,
            task_name TEXT NOT NULL,
            completed INTEGER NOT NULL,
            focus_score INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """
    )

    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS subjects (
            id {pk},
            user_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            natural_difficulty INTEGER NOT NULL,
            user_difficulty INTEGER NOT NULL,
            hours REAL NOT NULL,
            color TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """
    )

    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS lectures (
            id {pk},
            user_id INTEGER NOT NULL,
            subject_name TEXT NOT NULL,
            filename TEXT NOT NULL,
            pages INTEGER NOT NULL,
            natural_difficulty INTEGER NOT NULL,
            user_difficulty INTEGER NOT NULL,
            recommended_minutes INTEGER NOT NULL,
            adjusted_minutes INTEGER NOT NULL,
            level_assessment TEXT NOT NULL,
            key_topics TEXT NOT NULL,
            ai_reasoning TEXT NOT NULL,
            engine_used TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """
    )

    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS saved_schedules (
            id {pk},
            user_id INTEGER NOT NULL,
            algorithm TEXT NOT NULL,
            energy_state TEXT NOT NULL,
            schedule_json TEXT NOT NULL,
            minimax_score REAL NOT NULL,
            burnout_risk REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """
    )

    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS session_feedback (
            id {pk},
            user_id INTEGER NOT NULL,
            subject_name TEXT NOT NULL,
            day_name TEXT NOT NULL,
            time_range TEXT NOT NULL,
            planned_hours REAL NOT NULL,
            actual_hours REAL NOT NULL,
            followed INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """
    )

    if _is_postgres():
        cur.execute("ALTER TABLE sessions ADD COLUMN IF NOT EXISTS expires_at TEXT")
        cur.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS onboarding_required INTEGER NOT NULL DEFAULT 0")
    else:
        cur.execute("PRAGMA table_info(sessions)")
        sess_cols = {row[1] for row in cur.fetchall()}
        if "expires_at" not in sess_cols:
            cur.execute("ALTER TABLE sessions ADD COLUMN expires_at TEXT")
        cur.execute("PRAGMA table_info(users)")
        user_cols = {row[1] for row in cur.fetchall()}
        if "onboarding_required" not in user_cols:
            cur.execute("ALTER TABLE users ADD COLUMN onboarding_required INTEGER NOT NULL DEFAULT 0")

    conn.commit()
    conn.close()
    seed_demo_accounts(db_path)


def _hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return dk.hex()


def _seed_default_subjects(user_id: int, db_path: str = DB_PATH) -> None:
    defaults = [
        ("Math 3", 4, 5, 4.0, "#b91c1c"),
        ("Data Structures", 4, 4, 3.5, "#15803d"),
        ("AI Search & MDP", 4, 4, 3.0, "#0284c7"),
        ("Logic", 3, 3, 2.5, "#0f766e"),
    ]
    conn = get_connection(db_path)
    cur = conn.cursor()
    now = datetime.utcnow().isoformat()
    for name, nat_d, usr_d, hrs, col in defaults:
        cur.execute(
            _q(
                """
                INSERT INTO subjects (user_id, name, natural_difficulty, user_difficulty, hours, color, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """
            ),
            (user_id, name, nat_d, usr_d, hrs, col, now),
        )
    conn.commit()
    conn.close()


def create_user(
    username: str,
    email: str,
    full_name: str,
    password: str,
    db_path: str = DB_PATH,
    seed_subjects: bool = False,
    onboarding_required: bool = False,
) -> Dict[str, Any]:
    conn = get_connection(db_path)
    cur = conn.cursor()

    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    now = datetime.utcnow().isoformat()

    try:
        user_id = _insert_row(
            cur,
            """
            INSERT INTO users (username, email, full_name, password_hash, salt, created_at, onboarding_required)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (username.strip().lower(), email.strip().lower(), full_name.strip(), pw_hash, salt, now, 1 if onboarding_required else 0),
        )
        conn.commit()
    except Exception as exc:
        conn.rollback()
        conn.close()
        err_msg = str(exc).lower()
        if "unique" in err_msg or "duplicate" in err_msg or isinstance(exc, sqlite3.IntegrityError):
            raise ValueError("Username or email already exists.") from exc
        raise
    conn.close()

    if seed_subjects:
        _seed_default_subjects(user_id, db_path)

    return {
        "id": user_id,
        "username": username.strip().lower(),
        "email": email.strip().lower(),
        "full_name": full_name.strip(),
        "created_at": now,
        "onboarding_required": bool(onboarding_required),
    }


def authenticate_user(
    identifier: str,
    password: str,
    db_path: str = DB_PATH,
) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    cur = conn.cursor()

    ident = identifier.strip().lower()
    cur.execute(_q("SELECT * FROM users WHERE username = ? OR email = ?"), (ident, ident))
    row = cur.fetchone()
    if not row:
        conn.close()
        return None

    expected_hash = _hash_password(password, row["salt"])
    if not hmac.compare_digest(expected_hash, row["password_hash"]):
        conn.close()
        return None

    token = secrets.token_urlsafe(32)
    now_dt = datetime.utcnow()
    now = now_dt.isoformat()
    expires_at = (now_dt + timedelta(days=7)).isoformat()
    cur.execute(
        _q("INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)"),
        (token, row["id"], now, expires_at),
    )
    conn.commit()
    conn.close()

    return {
        "token": token,
        "user": {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"],
            "full_name": row["full_name"],
            "onboarding_required": bool(row["onboarding_required"]) if "onboarding_required" in row.keys() else False,
        },
    }


def get_user_by_token(token: str, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    conn = get_connection(db_path)
    cur = conn.cursor()
    now = datetime.utcnow().isoformat()
    cur.execute(
        _q(
            """
            SELECT u.id, u.username, u.email, u.full_name, u.created_at, u.onboarding_required
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ? AND (s.expires_at IS NULL OR s.expires_at > ?)
            """
        ),
        (token, now),
    )
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    d["onboarding_required"] = bool(d.get("onboarding_required", 0))
    return d


def delete_session(token: str, db_path: str = DB_PATH) -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(_q("DELETE FROM sessions WHERE token = ?"), (token,))
    conn.commit()
    conn.close()


# =====================================================================
# STUDY LOGS
# =====================================================================

def add_study_log(
    user_id: int,
    log_date: str,
    time_of_day: str,
    energy_level: str,
    task_difficulty: str,
    task_name: str,
    completed: bool,
    focus_score: int,
    db_path: str = DB_PATH,
) -> Dict[str, Any]:
    conn = get_connection(db_path)
    cur = conn.cursor()
    now = datetime.utcnow().isoformat()
    log_id = _insert_row(
        cur,
        """
        INSERT INTO study_logs (
            user_id, log_date, time_of_day, energy_level,
            task_difficulty, task_name, completed, focus_score, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            log_date,
            time_of_day,
            energy_level,
            task_difficulty,
            task_name.strip(),
            1 if completed else 0,
            max(0, min(100, int(focus_score))),
            now,
        ),
    )
    conn.commit()
    conn.close()

    return {
        "id": log_id,
        "log_date": log_date,
        "time_of_day": time_of_day,
        "energy_level": energy_level,
        "task_difficulty": task_difficulty,
        "task_name": task_name.strip(),
        "completed": bool(completed),
        "focus_score": max(0, min(100, int(focus_score))),
        "created_at": now,
    }


def get_study_logs(user_id: int, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        _q(
            """
            SELECT id, log_date, time_of_day, energy_level, task_difficulty,
                   task_name, completed, focus_score, created_at
            FROM study_logs
            WHERE user_id = ?
            ORDER BY log_date ASC, id ASC
            """
        ),
        (user_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    for r in rows:
        r["completed"] = bool(r["completed"])
    return rows


# =====================================================================
# SUBJECTS & LECTURES
# =====================================================================

def get_subjects(user_id: int, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        _q(
            """
            SELECT id, name, natural_difficulty, user_difficulty, hours, color
            FROM subjects
            WHERE user_id = ?
            ORDER BY id ASC
            """
        ),
        (user_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def add_subject(
    user_id: int,
    name: str,
    natural_difficulty: int,
    user_difficulty: int,
    hours: float,
    color: str,
    db_path: str = DB_PATH,
) -> Dict[str, Any]:
    conn = get_connection(db_path)
    cur = conn.cursor()
    now = datetime.utcnow().isoformat()
    sid = _insert_row(
        cur,
        """
        INSERT INTO subjects (user_id, name, natural_difficulty, user_difficulty, hours, color, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (user_id, name.strip(), int(natural_difficulty), int(user_difficulty), float(hours), color, now),
    )
    conn.commit()
    conn.close()
    return {
        "id": sid,
        "name": name.strip(),
        "natural_difficulty": int(natural_difficulty),
        "user_difficulty": int(user_difficulty),
        "hours": float(hours),
        "color": color,
    }


def delete_subject(user_id: int, subject_id: int, db_path: str = DB_PATH) -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(_q("DELETE FROM subjects WHERE id = ? AND user_id = ?"), (subject_id, user_id))
    conn.commit()
    conn.close()


def save_lecture(user_id: int, subject_name: str, analysis: Dict[str, Any], db_path: str = DB_PATH) -> Dict[str, Any]:
    conn = get_connection(db_path)
    cur = conn.cursor()
    now = datetime.utcnow().isoformat()
    lid = _insert_row(
        cur,
        """
        INSERT INTO lectures (
            user_id, subject_name, filename, pages, natural_difficulty,
            user_difficulty, recommended_minutes, adjusted_minutes,
            level_assessment, key_topics, ai_reasoning, engine_used, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            subject_name.strip(),
            analysis["filename"],
            analysis["pages"],
            analysis["natural_difficulty"],
            analysis["user_difficulty"],
            analysis["recommended_minutes"],
            analysis["adjusted_minutes"],
            analysis["level_assessment"],
            json.dumps(analysis["key_topics"]),
            analysis["ai_reasoning"],
            analysis["engine_used"],
            now,
        ),
    )
    conn.commit()
    conn.close()
    return {"id": lid, "subject_name": subject_name.strip(), **analysis, "created_at": now}


def get_lectures(user_id: int, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(_q("SELECT * FROM lectures WHERE user_id = ? ORDER BY id DESC"), (user_id,))
    rows = []
    for r in cur.fetchall():
        d = dict(r)
        d["key_topics"] = json.loads(d["key_topics"])
        rows.append(d)
    conn.close()
    return rows


def delete_lecture(user_id: int, lecture_id: int, db_path: str = DB_PATH) -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(_q("DELETE FROM lectures WHERE id = ? AND user_id = ?"), (lecture_id, user_id))
    conn.commit()
    conn.close()


# =====================================================================
# SAVED SCHEDULES
# =====================================================================

def save_schedule_record(
    user_id: int,
    algorithm: str,
    energy_state: str,
    schedule_payload: Dict[str, Any],
    minimax_score: float,
    burnout_risk: float,
    db_path: str = DB_PATH,
) -> int:
    conn = get_connection(db_path)
    cur = conn.cursor()
    now = datetime.utcnow().isoformat()
    rec_id = _insert_row(
        cur,
        """
        INSERT INTO saved_schedules (
            user_id, algorithm, energy_state, schedule_json,
            minimax_score, burnout_risk, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            algorithm,
            energy_state,
            json.dumps(schedule_payload),
            float(minimax_score),
            float(burnout_risk),
            now,
        ),
    )
    conn.commit()
    conn.close()
    return rec_id


def get_saved_schedules(user_id: int, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        _q(
            """
            SELECT id, algorithm, energy_state, schedule_json,
                   minimax_score, burnout_risk, created_at
            FROM saved_schedules
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 20
            """
        ),
        (user_id,),
    )
    rows = []
    for r in cur.fetchall():
        item = dict(r)
        item["schedule"] = json.loads(item.pop("schedule_json"))
        rows.append(item)
    conn.close()
    return rows


# =====================================================================
# 3 PRE-SEEDED 7-DAY DEMO ACCOUNTS (FOR LIVE PRESENTATION)
# =====================================================================

def seed_demo_accounts(db_path: str = DB_PATH) -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT username FROM users WHERE username IN ('omar_peak', 'salma_drop', 'youssef_procrastinator')"
    )
    existing = cur.fetchall()
    existing_names = {r["username"] for r in existing}
    conn.close()

    today = datetime.utcnow().date()

    # Demo 1: Omar - Consistent Morning Peak Student (No Drop)
    if "omar_peak" not in existing_names:
        u1 = create_user("omar_peak", "omar@cs.edu", "عمر (نشيط ومستقر)", "123456", db_path, seed_subjects=True)
        logs_omar = [
            (6, "Morning", "High", "Hard", "Math 3 Proofs", True, 88),
            (5, "Morning", "High", "Hard", "A* Search Lab", True, 90),
            (4, "Afternoon", "Medium", "Medium", "Data Structures", True, 82),
            (3, "Morning", "High", "Hard", "MDP Bellman Eq", True, 91),
            (2, "Morning", "High", "Medium", "Logic Gates", True, 86),
            (1, "Afternoon", "Medium", "Medium", "AI Minimax", True, 84),
            (0, "Morning", "High", "Hard", "Graph Theory", True, 89),
        ]
        for offset, tod, en, diff, task, comp, foc in logs_omar:
            add_study_log(u1["id"], (today - timedelta(days=offset)).isoformat(), tod, en, diff, task, comp, foc, db_path)

    # Demo 2: Salma - Weekly & Daily Drop Detected (Triggers Adaptive Rescheduling)
    if "salma_drop" not in existing_names:
        u2 = create_user("salma_drop", "salma@cs.edu", "سلمى (هبوط أسبوعي Drop)", "123456", db_path, seed_subjects=True)
        logs_salma = [
            (6, "Morning", "High", "Hard", "Math 3 Integrals", True, 85),
            (5, "Morning", "High", "Medium", "Logic Proofs", True, 82),
            (4, "Afternoon", "Medium", "Hard", "Data Structures", True, 78),
            (3, "Evening", "Medium", "Medium", "AI DFS/BFS", True, 76),
            (2, "Evening", "Low", "Hard", "Math 3 Series", False, 48),
            (1, "Night", "Low", "Hard", "Data Structures Trees", False, 42),
            (0, "Night", "Low", "Medium", "AI Greedy", False, 38),
        ]
        for offset, tod, en, diff, task, comp, foc in logs_salma:
            add_study_log(u2["id"], (today - timedelta(days=offset)).isoformat(), tod, en, diff, task, comp, foc, db_path)

    # Demo 3: Youssef - Night Procrastinator & Needs Extra Time on Hard Subjects
    if "youssef_procrastinator" not in existing_names:
        u3 = create_user("youssef_procrastinator", "youssef@cs.edu", "يوسف (تسويف ليلي)", "123456", db_path, seed_subjects=True)
        logs_youssef = [
            (6, "Morning", "High", "Medium", "Logic", True, 80),
            (5, "Night", "Low", "Hard", "Math 3", False, 35),
            (4, "Night", "Low", "Hard", "Data Structures", False, 30),
            (3, "Morning", "High", "Hard", "AI Search", True, 78),
            (2, "Night", "Low", "Medium", "Logic", False, 45),
            (1, "Afternoon", "Medium", "Medium", "Data Structures", True, 72),
            (0, "Night", "Low", "Hard", "Math 3 Proofs", False, 32),
        ]
        for offset, tod, en, diff, task, comp, foc in logs_youssef:
            add_study_log(u3["id"], (today - timedelta(days=offset)).isoformat(), tod, en, diff, task, comp, foc, db_path)


# =====================================================================
# SESSION FEEDBACK (1-WEEK MENTAL TRACKING & PACE CALIBRATION)
# =====================================================================

def add_session_feedback(
    user_id: int,
    subject_name: str,
    day_name: str,
    time_range: str,
    planned_hours: float,
    actual_hours: float,
    followed: bool,
    db_path: str = DB_PATH,
) -> Dict[str, Any]:
    conn = get_connection(db_path)
    cur = conn.cursor()
    now = datetime.utcnow().isoformat()
    clean_planned = max(0.25, float(planned_hours))
    clean_actual = max(0.0, float(actual_hours))
    fid = _insert_row(
        cur,
        """
        INSERT INTO session_feedback (
            user_id, subject_name, day_name, time_range,
            planned_hours, actual_hours, followed, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            subject_name.strip(),
            day_name.strip(),
            time_range.strip(),
            clean_planned,
            clean_actual,
            1 if followed else 0,
            now,
        ),
    )
    conn.commit()
    conn.close()
    return {
        "id": fid,
        "subject_name": subject_name.strip(),
        "day_name": day_name.strip(),
        "time_range": time_range.strip(),
        "planned_hours": clean_planned,
        "actual_hours": clean_actual,
        "followed": bool(followed),
        "created_at": now,
    }


def get_session_feedback(user_id: int, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        _q(
            """
            SELECT id, subject_name, day_name, time_range,
                   planned_hours, actual_hours, followed, created_at
            FROM session_feedback
            WHERE user_id = ?
            ORDER BY id ASC
            """
        ),
        (user_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    for r in rows:
        r["followed"] = bool(r["followed"])
        r["planned_hours"] = float(r["planned_hours"])
        r["actual_hours"] = float(r["actual_hours"])
    return rows


def unlock_user_onboarding(user_id: int, db_path: str = DB_PATH) -> None:
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(_q("UPDATE users SET onboarding_required = 0 WHERE id = ?"), (user_id,))
    conn.commit()
    conn.close()
