"""Offline-tested selection gate. It never issues an action, starts work or reads a future reply early."""
from dataclasses import dataclass
from concurrent.futures import wait
from time import perf_counter

PERIOD = 1/20
RESERVE = PERIOD/2


@dataclass(frozen=True)
class Check:
    action: str
    reason: str
    at: float
    due: float | None = None
    cutoff: float | None = None


def _wait(future, timeout):
    wait((future,), timeout=timeout)


def before_repeat(future, *, last, holds, steps, committed=False, done=False,
                  now=perf_counter, await_one=_wait):
    """Call only on the simulation thread, in place of committing a repeat neutral action.

    last is the prior native step's actual start in monotonic seconds. The
    existing clock retains its normal lower bound on the next native start.
    The caller must check the deadline again after building the real command.
    """
    if done or committed:
        return Check("none", "finished" if done else "already_committed", now())
    if last is None or holds < 1 or steps != holds:
        return Check("unchanged", "not_a_repeat_neutral_prefix", now())
    due = last + PERIOD
    cutoff = due - RESERVE
    ready = future.done()
    t = now()
    if not ready and t < cutoff:
        await_one(future, cutoff - t)
        ready = future.done()
        initial = False
    else:
        initial = True
    if ready:
        # No timeout classification of model errors. Exceptions, including
        # a worker's own TimeoutError or cancellation, must reach the caller.
        error = future.exception()
        if error is not None:
            raise error
    end = now()
    if end > due:
        return Check("review", "cycle_missed", end, due, cutoff)
    if ready and initial:
        return Check("rank", "already_ready", end, due, cutoff)
    if ready and end <= cutoff:
        return Check("rank", "became_ready", end, due, cutoff)
    return Check("hold", "late_check" if ready else "pending", end, due, cutoff)


def timing(check, constructed):
    """Report a command preparation overrun. Never advance the clock or catch up."""
    if check.action not in ("rank", "hold") or constructed < check.at:
        raise ValueError("no uncommitted command to time")
    return dict(earliest=max(check.due, constructed), late=max(0.,constructed-check.due))
