"""Cooperative cancellation shared by retrieval and decoding in a worker thread."""

from contextvars import ContextVar
from threading import Event

cancelled: ContextVar[Event | None] = ContextVar("cancelled", default=None)


def stop_requested(*args, **kwargs) -> bool:
    stop = cancelled.get()
    return stop is not None and stop.is_set()


def check_cancelled():
    if stop_requested():
        raise TimeoutError("Inference cancelled")
