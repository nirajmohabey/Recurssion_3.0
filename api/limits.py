"""Bounded request buffering and inference admission for one local corpus."""

import asyncio
from collections import deque
from hmac import compare_digest
import os
from threading import Event
import time

from fastapi import HTTPException, Request
from starlette.responses import JSONResponse

from generation.deadline import cancelled


class BoundedBody:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if len(body) + len(chunk) > 32768:
                return await JSONResponse({"detail": "Request too large"}, 413)(scope, receive, send)
            body.extend(chunk)
            if not event.get("more_body"):
                break

        async def replay():
            nonlocal body
            if body is None:
                return await receive()
            data, body = bytes(body), None
            return {"type": "http.request", "body": data, "more_body": False}

        await self.app(scope, replay, send)


def require_corpus(request: Request, include_text: bool):
    """A worker serves exactly one configured corpus. Its tokens are never shared across corpora."""
    auth = request.headers.getlist("authorization")
    if len(auth) == 1:
        for variable, full in (("RAG_CORPUS_TOKEN", True), ("RAG_CITATIONS_TOKEN", False)):
            key = os.environ.get(variable, "")
            if len(key) >= 32 and compare_digest(auth[0].encode(), ("Bearer " + key).encode()):
                if include_text and not full:
                    raise HTTPException(403, "Full passages require corpus access")
                return
    raise HTTPException(401, "Corpus authorization required", headers={"WWW-Authenticate": "Bearer"})


class InferenceBudget:
    """One native inference at a time. A timeout must not free a still-running slot."""

    def __init__(self, seconds=30):
        self.history = deque()
        self.busy = False
        self.seconds = seconds

    def _release(self, task):
        self.busy = False
        if not task.cancelled():
            task.exception()

    async def run(self, request, function, *args):
        host = request.client.host if request.client else "unknown"
        now = time.monotonic()
        while self.history and self.history[0][0] <= now - 60:
            self.history.popleft()
        if self.busy or len(self.history) >= 60 or sum(h == host for _, h in self.history) >= 12:
            raise HTTPException(429, "Inference capacity reached")
        self.busy = True
        self.history.append((now, host))
        stop = Event()
        token = cancelled.set(stop)
        try:
            task = asyncio.create_task(asyncio.to_thread(function, *args))
            task.add_done_callback(self._release)
            while not task.done():
                remaining = now + self.seconds - time.monotonic()
                if remaining <= 0 or await request.is_disconnected():
                    raise HTTPException(504, "Inference cancelled")
                await asyncio.wait({task}, timeout=min(0.25, remaining))
            return task.result()
        finally:
            stop.set()
            cancelled.reset(token)
