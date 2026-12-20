"""Typed publish/subscribe message bus with SQLite persistence (AG-2.1, AG-2.2, T-6)."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from src.agents_core.types import Message, MessageType


class MessageBus(ABC):
    """Transport-agnostic pub/sub interface swappable for Redis/RabbitMQ later (AG-2.2)."""

    @abstractmethod
    def publish(self, message: Message) -> Message:
        """Publish a message, assign its per-run sequence number, and notify subscribers."""

    @abstractmethod
    def subscribe(self, receiver: str, callback: Callable[[Message], None]) -> None:
        """Register a callback for messages addressed to `receiver` (or '*' for all)."""

    @abstractmethod
    def inbox(
        self,
        run_id: str,
        receiver: str,
        round_num: int | None = None,
    ) -> list[Message]:
        """Return ordered messages addressed to `receiver` (or '*') for `run_id`."""

    @abstractmethod
    def history(
        self,
        run_id: str,
        msg_type: MessageType | None = None,
        sender: str | None = None,
    ) -> list[Message]:
        """Return the full ordered message timeline for `run_id`."""

    @abstractmethod
    def clear_run(self, run_id: str) -> None:
        """Clear in-memory caches for `run_id` without deleting persisted rows."""


class InMemoryMessageBus(MessageBus):
    """In-memory pub/sub message bus with automatic SQLite persistence (`agent_messages`)."""

    def __init__(
        self,
        persist: bool = True,
        connect_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.persist = persist
        self._connect_fn = connect_fn
        self._subscribers: dict[str, list[Callable[[Message], None]]] = defaultdict(list)
        self._messages: dict[str, list[Message]] = defaultdict(list)
        self._seq: dict[str, int] = defaultdict(int)

    def _connect(self):
        if self._connect_fn is not None:
            return self._connect_fn()
        from src.product import store

        return store.connect()

    def publish(self, message: Message) -> Message:
        if not isinstance(message.msg_type, MessageType):
            message.msg_type = MessageType(str(message.msg_type))
        self._seq[message.run_id] += 1
        message.seq = self._seq[message.run_id]
        self._messages[message.run_id].append(message)

        if self.persist:
            self._save_message(message)

        notified: set[int] = set()
        targets = list(message.receivers) + ["*"]
        for target in targets:
            for cb in self._subscribers.get(target, []):
                if id(cb) not in notified:
                    notified.add(id(cb))
                    cb(message)
        return message

    def subscribe(self, receiver: str, callback: Callable[[Message], None]) -> None:
        self._subscribers[receiver].append(callback)

    def inbox(
        self,
        run_id: str,
        receiver: str,
        round_num: int | None = None,
    ) -> list[Message]:
        msgs = self.history(run_id)
        out = [
            m
            for m in msgs
            if (receiver in m.receivers or "*" in m.receivers)
            and (round_num is None or m.round == round_num)
        ]
        return out

    def history(
        self,
        run_id: str,
        msg_type: MessageType | None = None,
        sender: str | None = None,
    ) -> list[Message]:
        if run_id in self._messages:
            msgs = list(self._messages[run_id])
        elif self.persist:
            msgs = self._load_messages(run_id)
        else:
            msgs = []
        if msg_type is not None:
            msgs = [m for m in msgs if m.msg_type == msg_type]
        if sender is not None:
            msgs = [m for m in msgs if m.sender == sender]
        return msgs

    def clear_run(self, run_id: str) -> None:
        self._messages.pop(run_id, None)
        self._seq.pop(run_id, None)

    def _save_message(self, msg: Message) -> None:
        from src.product import store

        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO agent_messages "
                "(msg_id, run_id, seq, round, sender, receivers, type, payload_json, created_utc) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    msg.msg_id,
                    msg.run_id,
                    int(msg.seq),
                    int(msg.round),
                    msg.sender,
                    json.dumps(list(msg.receivers)),
                    msg.msg_type.value,
                    store._j(msg.payload),
                    msg.created_utc,
                ),
            )

    def _load_messages(self, run_id: str) -> list[Message]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT msg_id, run_id, seq, round, sender, receivers, type, payload_json, created_utc "
                "FROM agent_messages WHERE run_id = ? ORDER BY seq ASC",
                (run_id,),
            ).fetchall()
        out: list[Message] = []
        for r in rows:
            out.append(
                Message(
                    msg_id=r["msg_id"],
                    run_id=r["run_id"],
                    seq=int(r["seq"]),
                    round=int(r["round"]),
                    sender=r["sender"],
                    receivers=json.loads(r["receivers"] or "[]"),
                    msg_type=MessageType(r["type"]),
                    payload=json.loads(r["payload_json"] or "{}"),
                    created_utc=r["created_utc"],
                )
            )
        return out
