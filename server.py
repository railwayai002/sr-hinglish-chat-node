import gc
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Literal, Optional

import sympy as sp
from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from pydantic import BaseModel

NODE_NAME = "node2-hinglish-chat"
MODEL_REPO = os.getenv("MODEL_REPO", "Qwen/Qwen2.5-0.5B-Instruct-GGUF")
MODEL_FILE = os.getenv("MODEL_FILE", "qwen2.5-0.5b-instruct-q8_0.gguf")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/tmp/models"))
MODEL_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = os.getenv("DB_PATH", "/tmp/chat_memory.db")
MAX_HISTORY_TURNS = 6

app = FastAPI(title="SR AI Cluster — Node 2 (Fast Hinglish Chat + SymPy + SQLite Memory)")

_llm = None
_llm_lock = threading.Lock()
_db_lock = threading.Lock()
_load_error: str = ""
_loading: bool = False


class AskRequest(BaseModel):
    message: str
    user_id: str = "default"
    mode: Literal["chat", "plan"] = "chat"


def _init_db():
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_user ON chat_history(user_id, id DESC)")
        conn.commit()
        conn.close()


def _get_history(user_id: str, limit: int = MAX_HISTORY_TURNS) -> list[dict]:
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT role, content FROM chat_history WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        conn.close()
    rows.reverse()
    return [{"role": r[0], "content": r[1]} for r in rows]


def _save_turn(user_id: str, user_msg: str, assistant_msg: str):
    now = time.time()
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO chat_history (user_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
            (user_id, user_msg[:400], now),
        )
        conn.execute(
            "INSERT INTO chat_history (user_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
            (user_id, assistant_msg[:400], now + 0.001),
        )
        # Keep DB compact per user (last 20 rows)
        conn.execute(
            """
            DELETE FROM chat_history
            WHERE user_id = ? AND id NOT IN (
                SELECT id FROM chat_history WHERE user_id = ? ORDER BY id DESC LIMIT 20
            )
            """,
            (user_id, user_id),
        )
        conn.commit()
        conn.close()


def solve_sympy_math(text: str) -> Optional[str]:
    t = (
        text.lower()
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace(",", "")
        .strip()
    )
    t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", t)
    m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", t)
    if m_pct:
        p, total = sp.Rational(m_pct.group(1)), sp.Rational(m_pct.group(2))
        val = (p / 100) * total
        return f"{m_pct.group(1)}% of {m_pct.group(2)} = {float(val):g}"

    m_expr = re.search(r"([\d()+\-*/^%.\s]+)", t)
    if m_expr:
        expr = re.sub(r"\s+", "", m_expr.group(1)).replace("^", "**").strip()
        if re.search(r"\d\s*[+\-*/%]\s*\d", expr):
            try:
                val = sp.sympify(expr).evalf()
                if val.is_number:
                    fval = float(val)
                    fmt = (
                        f"{int(round(fval)):,}"
                        if abs(fval - round(fval)) < 1e-9
                        else f"{fval:,.4f}".rstrip("0").rstrip(".")
                    )
                    return f"{expr.replace('**', '^')} = {fmt}"
            except Exception:
                return None
    return None


def _ensure_model_loaded():
    global _llm, _load_error, _loading
    if _llm is not None:
        return _llm
    with _llm_lock:
        if _llm is not None:
            return _llm
        _loading = True
        try:
            from llama_cpp import Llama

            local_path = hf_hub_download(
                repo_id=MODEL_REPO,
                filename=MODEL_FILE,
                local_dir=str(MODEL_DIR),
                local_dir_use_symlinks=False,
            )
            gc.collect()
            _llm = Llama(
                model_path=local_path,
                n_ctx=1024,
                n_threads=2,
                n_batch=256,
                use_mmap=True,
                use_mlock=False,
                verbose=False,
            )
            _load_error = ""
            gc.collect()
        except Exception as e:
            _load_error = str(e)
            raise
        finally:
            _loading = False
    return _llm


@app.on_event("startup")
def _startup():
    _init_db()
    threading.Thread(target=_safe_preload, daemon=True).start()


def _safe_preload():
    try:
        _ensure_model_loaded()
    except Exception:
        pass


@app.get("/")
def health():
    return {
        "ok": True,
        "node": NODE_NAME,
        "role": "Fast Hinglish Chat, SymPy Math Solver & SQLite Chat Memory",
        "model_repo": MODEL_REPO,
        "model_file": MODEL_FILE,
        "model_loaded": _llm is not None,
        "model_loading": _loading,
        "load_error": _load_error or None,
        "ram_config": {"n_ctx": 1024, "n_threads": 2, "use_mmap": True},
    }


@app.delete("/memory/{user_id}")
def clear_memory(user_id: str):
    _init_db()
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("DELETE FROM chat_history WHERE user_id = ?", (user_id,))
        conn.commit()
        conn.close()
    return {"ok": True, "cleared_user_id": user_id}


@app.post("/ask")
def ask(req: AskRequest):
    t0 = time.perf_counter()
    _init_db()
    math_result = solve_sympy_math(req.message)

    try:
        llm = _ensure_model_loaded()
    except Exception as e:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": bool(math_result),
            "node": NODE_NAME,
            "model": MODEL_FILE,
            "mode": req.mode,
            "reply": f"Exact math answer: {math_result}" if math_result else f"Model loading/error: {e}",
            "math_result": math_result,
            "latency_ms": ms,
        }

    system_prompt = (
        "You are SR AI, a friendly, fast Hinglish/Hindi/English chat buddy. "
        "Keep replies short, natural, helpful, and conversational."
    )
    if math_result:
        system_prompt += f" Verified exact SymPy math calculation: {math_result}. Always state this exact number."

    history = _get_history(req.user_id)
    messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": req.message}]

    with _llm_lock:
        out = llm.create_chat_completion(
            messages=messages,
            max_tokens=200,
            temperature=0.6,
            top_p=0.9,
        )
    reply_text = (out["choices"][0]["message"]["content"] or "").strip()
    _save_turn(req.user_id, req.message, reply_text)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "ok": True,
        "node": NODE_NAME,
        "model": MODEL_FILE,
        "mode": req.mode,
        "reply": reply_text,
        "math_result": math_result,
        "latency_ms": ms,
    }
