"""Structured logging with request ID support and Windows console safety."""
from __future__ import annotations

import logging
import sys
import time
import uuid
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable

# Force UTF-8 stdout/stderr on Windows when possible
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── Context variable for request ID ───────────────────────────────────────────
_request_id: ContextVar[str] = ContextVar("request_id", default="")


def get_request_id() -> str:
    return _request_id.get() or "no-request"


def set_request_id(rid: str) -> None:
    _request_id.set(rid)


class SafeStreamHandler(logging.StreamHandler):
    """StreamHandler that never crashes on encoding issues on Windows."""
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            stream = self.stream
            try:
                stream.write(msg + self.terminator)
            except UnicodeEncodeError:
                safe_msg = msg.encode("ascii", errors="backslashreplace").decode("ascii")
                stream.write(safe_msg + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)


# ── Logger factory ─────────────────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = SafeStreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)-8s [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


# ── Timing decorator ───────────────────────────────────────────────────────────
def timed(label: str | None = None) -> Callable:
    """Decorator that logs execution time of a function."""

    def decorator(fn: Callable) -> Callable:
        name = label or fn.__name__

        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            log = get_logger(fn.__module__)
            t0 = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
                elapsed = (time.perf_counter() - t0) * 1000
                log.info("[%s] %s completed in %.1f ms", get_request_id(), name, elapsed)
                return result
            except Exception as exc:
                elapsed = (time.perf_counter() - t0) * 1000
                log.error(
                    "[%s] %s failed after %.1f ms: %s",
                    get_request_id(),
                    name,
                    elapsed,
                    exc,
                )
                raise

        @wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            log = get_logger(fn.__module__)
            t0 = time.perf_counter()
            try:
                result = await fn(*args, **kwargs)
                elapsed = (time.perf_counter() - t0) * 1000
                log.info("[%s] %s completed in %.1f ms", get_request_id(), name, elapsed)
                return result
            except Exception as exc:
                elapsed = (time.perf_counter() - t0) * 1000
                log.error(
                    "[%s] %s failed after %.1f ms: %s",
                    get_request_id(),
                    name,
                    elapsed,
                    exc,
                )
                raise

        import asyncio
        if asyncio.iscoroutinefunction(fn):
            return async_wrapper
        return wrapper

    return decorator
