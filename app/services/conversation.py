"""Conversation memory service.

Maintains per-conversation message history. Keeps last N turns to avoid
sending the entire history to the LLM.
"""
from __future__ import annotations

import uuid
from typing import Dict, List, Optional


class ConversationTurn:
    __slots__ = ("role", "content")

    def __init__(self, role: str, content: str) -> None:
        self.role = role        # "user" | "assistant"
        self.content = content


class ConversationStore:
    """Thread-safe in-memory conversation store."""

    def __init__(self, max_turns: int = 6) -> None:
        self._max_turns = max_turns
        self._store: Dict[str, List[ConversationTurn]] = {}

    def new_conversation(self) -> str:
        """Create and return a new conversation_id."""
        cid = str(uuid.uuid4())
        self._store[cid] = []
        return cid

    def get_or_create(self, conversation_id: Optional[str]) -> str:
        """Return existing ID or create a new one if None / unknown."""
        if conversation_id and conversation_id in self._store:
            return conversation_id
        return self.new_conversation()

    def add_turn(self, conversation_id: str, role: str, content: str) -> None:
        history = self._store.setdefault(conversation_id, [])
        history.append(ConversationTurn(role=role, content=content))
        # Keep only the last N turns (1 turn = user + assistant = 2 entries)
        max_entries = self._max_turns * 2
        if len(history) > max_entries:
            self._store[conversation_id] = history[-max_entries:]

    def get_history(self, conversation_id: str) -> List[ConversationTurn]:
        return self._store.get(conversation_id, [])

    def get_history_text(self, conversation_id: str) -> str:
        """Return history as a formatted string for use in prompts."""
        turns = self.get_history(conversation_id)
        if not turns:
            return ""
        lines = []
        for t in turns:
            label = "User" if t.role == "user" else "Assistant"
            lines.append(f"{label}: {t.content}")
        return "\n".join(lines)

    def clear(self, conversation_id: str) -> None:
        self._store.pop(conversation_id, None)

    def is_follow_up(self, conversation_id: str) -> bool:
        """True if the conversation has prior turns (potential follow-up)."""
        return bool(self._store.get(conversation_id))


# ── Singleton ──────────────────────────────────────────────────────────────────
_store: Optional[ConversationStore] = None


def get_conversation_store() -> ConversationStore:
    global _store
    if _store is None:
        from app.config import get_settings
        cfg = get_settings()
        _store = ConversationStore(max_turns=cfg.max_history_turns)
    return _store
