"""Client event boundary. Raw driver messages never become UI states."""
import logging
from contextlib import contextmanager
from time import perf_counter_ns

from shared.protocol.failures import error_tag


END_REASONS = frozenset({"local", "remote", "connection", "queue", "timeout", "audio", "video"})

# Private logger: no root handlers or messages from third-party codecs.
_video = logging.Logger("skydivelight.video", logging.INFO)


@contextmanager
def video_diagnostics(directory):
    """Keep exceptional events off the input/media threads. Never record the frame."""
    from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
    from queue import SimpleQueue

    try:
        directory.mkdir(parents=True, exist_ok=True)
        sink = RotatingFileHandler(directory / "video.log", maxBytes=128 * 1024,
                                   backupCount=1, encoding="utf-8", delay=True)
    except OSError:
        yield
        return
    sink.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    handler = QueueHandler(SimpleQueue())
    listener = QueueListener(handler.queue, sink)
    listener.start()
    _video.addHandler(handler)
    try:
        yield
    finally:
        _video.removeHandler(handler)
        listener.stop()
        sink.close()


def video_event(event, retries, last_frame, reason="-", hresult=None, *, decoded=None):
    if not _video.handlers:
        return
    if reason not in ("-", "stream_end", "UnexpectedVideoEnd", "TransientCaptureError",
                      "TransientEncodeError", "PermissionError", "OSError", "TimeoutError",
                      "RuntimeError", "ValueError"):
        reason = "other"
    code = f"0x{hresult & 0xffffffff:08x}" if type(hresult) is int else "-"
    age = max(0, perf_counter_ns() - last_frame.captured_ns) // 1_000_000 if last_frame else -1
    _video.info("event=%s retries=%d reason=%s hresult=%s last_seq=%d age_ms=%d decoded=%s",
                event, retries, reason, code, last_frame.seq if last_frame else -1, age,
                decoded if type(decoded) is int else "-")


def connection_failure(link, error=None):
    """A peer-reported transport failure takes precedence over its local symptom."""
    fatal = getattr(link, "error", None)
    if fatal is not None:
        return fatal
    return error if isinstance(error, (ConnectionError, TimeoutError, BufferError)) else None


def end_reason(error, source="remote"):
    """Classify the first fault without logging text supplied by a peer or a driver."""
    if isinstance(error, BufferError):
        return "queue"
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, ConnectionError) or (error is not None and source == "remote"):
        return "connection"
    return source


def interrupted(reason):
    kind = {"queue": BufferError, "timeout": TimeoutError}.get(reason, ConnectionError)
    return kind(f"session interrupted ({reason})")


@contextmanager
def cleanup_step(primary, stage, *, timeout_detail=None):
    """Preserve the first error. A standalone cleanup failure is still fatal."""
    try:
        yield
    except Exception as error:
        reason = error_tag(error)
        if primary is None:
            raise
        detail = timeout_detail if timeout_detail and isinstance(error, TimeoutError) else reason
        primary.add_note(f"{stage} also failed: {detail}")
