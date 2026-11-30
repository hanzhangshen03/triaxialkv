"""Cross-process reservation of mock-service port bands for parallel batches.

Each claw-eval *batch* shifts its tasks' mock-service **host** ports by
``port_base_offset + slot*STRIDE`` (see ``ServiceManager`` and
``TaskDefinition.apply_port_offset``). Two batches that share a
``port_base_offset`` therefore bind the same host ports, and the second one dies
with ``EADDRINUSE``. Namespacing the sandbox *container* names (batch_id) does
not help here: these ports are bound by mock-service subprocesses on the host,
not inside the containers.

When the user does not pin ``--port-base-offset``, :func:`reserve_port_band`
atomically hands each concurrent batch a distinct, non-overlapping band so
parallel runs just work. The reservation is a PID-stamped lockfile under a shared
temp dir, claimed while holding a directory-wide ``flock`` mutex so concurrent
claims cannot interleave. Stale reservations (owner process gone) are reclaimed
automatically, so a hard kill that skips cleanup is recovered by the next batch.
"""
from __future__ import annotations

import atexit
import os
import tempfile
from pathlib import Path
from typing import Callable

# Mock-service task ports live in ~9100-9129 (span 30); a STRIDE > 30 keeps
# adjacent worker slots disjoint. These mirror the constants in cli.cmd_batch.
_TASK_PORT_TOP = 9129        # highest port a task at offset 0 can bind
_EPHEMERAL_FLOOR = 32768     # stay below the OS ephemeral port range

_BAND_DIR = Path(tempfile.gettempdir()) / "claw-eval-port-bands"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by another user
    return True


def _noop() -> None:
    pass


def _max_port_for(offset: int, workers: int, stride: int) -> int:
    """Highest host port the batch would bind at this offset."""
    return _TASK_PORT_TOP + offset + (workers - 1) * stride


def reserve_port_band(
    *, explicit: int | None, workers: int, stride: int, batch_id: str
) -> tuple[int | None, Callable[[], None]]:
    """Pick a ``port_base_offset`` for this batch.

    Returns ``(offset, release)``. ``release()`` frees the reservation and is
    also registered with :mod:`atexit` for crash safety. On error ``offset`` is
    ``None`` (an explanatory message has already been printed) and the caller
    should abort the batch.

    * ``explicit`` is not None -> use it verbatim (manual override); only the
      ephemeral-range ceiling is validated and no reservation is held.
    * ``explicit`` is None     -> atomically reserve the lowest free band that
      does not overlap any other live batch.
    """
    if explicit is not None:
        if _max_port_for(explicit, workers, stride) >= _EPHEMERAL_FLOOR:
            max_safe = (_EPHEMERAL_FLOOR - 1 - _TASK_PORT_TOP - explicit) // stride + 1
            print(
                f"[ERROR] --port-base-offset {explicit} with {workers} workers "
                f"would use port {_max_port_for(explicit, workers, stride)} "
                f"(>={_EPHEMERAL_FLOOR}, collides with ephemeral range). "
                f"Max workers for this offset: {max_safe}"
            )
            return None, _noop
        return explicit, _noop

    import fcntl  # POSIX only; imported lazily so the explicit path stays portable

    width = workers * stride  # offset-space span this batch owns
    _BAND_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = _BAND_DIR / ".registry.lock"

    band_file: Path | None = None
    offset = 0
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)  # serialize all claims across processes
        try:
            live: list[tuple[int, int]] = []
            for f in _BAND_DIR.glob("band-*.lock"):
                try:
                    start_s, end_s = f.stem.split("-")[1:3]
                    start, end = int(start_s), int(end_s)
                    pid = int(f.read_text().splitlines()[0])
                except (ValueError, IndexError, OSError):
                    continue
                if _pid_alive(pid):
                    live.append((start, end))
                else:
                    f.unlink(missing_ok=True)  # reclaim a dead batch's band

            while _max_port_for(offset, workers, stride) < _EPHEMERAL_FLOOR:
                lo, hi = offset, offset + width
                # overlap iff lo < other.end and other.start < hi
                if not any(lo < e and s < hi for (s, e) in live):
                    band_file = _BAND_DIR / f"band-{lo}-{hi}.lock"
                    band_file.write_text(f"{os.getpid()}\n{batch_id}\n")
                    break
                offset += stride
            else:
                print(
                    f"[ERROR] no free port band below {_EPHEMERAL_FLOOR} for "
                    f"{workers} workers — too many concurrent batches. Finish "
                    f"some, or pass --port-base-offset explicitly."
                )
                return None, _noop
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)

    def release() -> None:
        if band_file is not None:
            try:
                band_file.unlink(missing_ok=True)
            except OSError:
                pass

    atexit.register(release)
    print(
        f"[batch] auto-assigned port_base_offset={offset} "
        f"(mock-service host ports ~{9100 + offset}-{_max_port_for(offset, workers, stride)}); "
        f"pass --port-base-offset to pin it"
    )
    return offset, release
