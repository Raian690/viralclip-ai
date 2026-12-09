"""Who is making the current request (set by the web middleware, read where jobs / batches / live monitors are created)."""
from contextvars import ContextVar

current_user: ContextVar = ContextVar("current_user", default=None)     # user id (int) or None


def owner():
    return current_user.get()
