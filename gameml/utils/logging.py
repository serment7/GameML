"""Cross-process logging configuration."""

import logging
import logging.handlers
import os
from datetime import datetime
from multiprocessing import Queue
from typing import Optional


class QueueHandler(logging.Handler):
    """Handler that sends log records to a multiprocessing queue."""

    def __init__(self, queue: Queue):
        super().__init__()
        self.queue = queue

    def emit(self, record):
        try:
            self.queue.put_nowait(self.format(record))
        except Exception:
            pass


def setup_process_logging(
    process_name: str,
    log_queue: Optional[Queue] = None,
    log_dir: str = "logs",
    level: int = logging.INFO,
) -> logging.Logger:
    """Set up logging for a child process.

    Configures the ROOT logger so all module loggers (gameml.strategy.*, etc.)
    inherit the handlers automatically.
    """
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    fmt = logging.Formatter(
        f"%(asctime)s | {process_name} | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # Queue handler for GUI
    if log_queue is not None:
        qh = QueueHandler(log_queue)
        qh.setFormatter(fmt)
        root.addHandler(qh)

    # File handler
    os.makedirs(log_dir, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    fh = logging.FileHandler(
        os.path.join(log_dir, f"{process_name}_{date_str}.log"), encoding="utf-8"
    )
    fh.setFormatter(fmt)
    root.addHandler(fh)

    return logging.getLogger(process_name)


def setup_root_logging(log_queue: Optional[Queue] = None, level: int = logging.INFO):
    """Set up root logger for the main process."""
    return setup_process_logging("main", log_queue, level=level)
