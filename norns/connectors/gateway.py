"""The gateway side of a worker: holds the connections Norns hands it."""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

from norns.connectors import Connection, Connector, Outbound

logger = logging.getLogger("norns.gateway")

MAX_BACKOFF = 60.0


class Gateway:
    def __init__(self, connectors: list[Connector], push: Callable[[str, dict], Awaitable[None]]):
        self.connectors = {c.name: c for c in connectors}
        self._push = push
        self.connections: dict[int, Connection] = {}
        self._tasks: dict[int, asyncio.Task] = {}

    def start(self, payload: dict) -> None:
        """connection_start: (re)start the listener with these settings."""
        connector = self.connectors.get(payload.get("connector"))
        if connector is None:
            logger.warning(f"Asked to hold {payload.get('name')}, but no connector serves {payload.get('connector')}")
            return
        self.stop(payload["id"])
        conn = Connection(payload, self._push)
        self.connections[conn.id] = conn
        self._tasks[conn.id] = asyncio.create_task(self._listen_forever(connector, conn))
        logger.info(f"Holding connection {conn.name} ({connector.name})")

    def stop(self, connection_id: int) -> None:
        """connection_stop: end the listener."""
        task = self._tasks.pop(connection_id, None)
        if task is not None:
            task.cancel()
        self.connections.pop(connection_id, None)

    def stop_all(self) -> None:
        for connection_id in list(self._tasks):
            self.stop(connection_id)

    async def deliver(self, payload: dict) -> None:
        """connection_deliver: send one message and say whether it went."""
        out = Outbound.from_payload(payload)
        conn = self.connections.get(payload.get("connection_id"))
        report = {"connection_id": payload.get("connection_id"), "message_id": out.message_id}
        if conn is None:
            await self._push("connection_sent", {**report, "ok": False, "detail": "not held here"})
            return
        try:
            external_id = await self.connectors[conn.connector].send(conn, out)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"{conn.name}: send failed: {e}")
            await self._push("connection_sent", {**report, "ok": False, "detail": str(e)[:200]})
        else:
            if isinstance(external_id, str) and external_id:
                report["external_id"] = external_id
            await self._push("connection_sent", {**report, "ok": True})

    async def _listen_forever(self, connector: Connector, conn: Connection) -> None:
        backoff = 1.0
        while True:
            try:
                await connector.listen(conn)
                return
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"{conn.name}: listener failed: {e}; restarting in {backoff:g}s")
                try:
                    await conn.status("error", detail=str(e)[:200])
                except Exception:
                    pass
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, MAX_BACKOFF)
