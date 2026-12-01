"""Run the annotation tools of one step one after another, or all at once (--parallel_tools).

When the tools run at once, the output of each tool (its program's log, progress bars,
warnings) is held back and written as one block when that tool finishes, so the lines
of different tools do not mix. Only the start, complete and failed lines appear at once.
"""
import io
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor


class _ToolStream(io.TextIOBase):
    """Text written by a tool's thread goes to that tool's buffer; other text to the real stream."""

    def __init__(self, stream, buffers):
        self.stream, self.buffers = stream, buffers

    def write(self, text):
        buffer = self.buffers.get(threading.get_ident())
        return (self.stream if buffer is None else buffer).write(text)

    def flush(self):
        self.stream.flush()

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", "utf-8")

    def isatty(self):
        return False


def _clean(text):
    """Keep the final state of progress bars (redrawn with \\r) and drop repeated lines."""
    lines = []
    for line in text.split("\n"):   # not splitlines(): it would also split at \r
        line = line.rsplit("\r", 1)[-1].rstrip()
        if line and (not lines or lines[-1] != line):
            lines.append(line)
    return lines


def _run_one(name, function, failed_steps):
    start = time.time()
    print(f"{name} processing start", flush=True)
    try:
        function()
    except Exception as e:
        logging.error(f"{name} processing failed: {e}")
        failed_steps.append(name)
    print(f"{name} processing complete", flush=True)
    logging.info(f"{name} processing time: {time.time() - start:.2f} seconds")


def run_tools(tools, failed_steps, parallel=False):
    """Run (name, function) pairs. A tool that raises is logged and added to failed_steps;
    the other tools go on either way."""
    if not parallel or len(tools) < 2:
        for name, function in tools:
            _run_one(name, function, failed_steps)
        return

    stdout, stderr = sys.stdout, sys.stderr
    buffers = {}
    lock = threading.Lock()
    # logging handlers keep the stream they were made with; point them at the routing stream too.
    handlers = [h for h in logging.getLogger().handlers
                if isinstance(h, logging.StreamHandler) and h.stream in (stdout, stderr)]
    old_streams = [h.stream for h in handlers]

    def work(name, function):
        start = time.time()
        buffer = buffers[threading.get_ident()] = io.StringIO()
        error = None
        try:
            function()
        except Exception as e:
            error = e
        finally:
            del buffers[threading.get_ident()]
        with lock:
            lines = _clean(buffer.getvalue())
            if lines:
                print(f"----- {name} output -----", file=stdout)
                for line in lines:
                    print(line, file=stdout)
                print(f"----- end of {name} output -----", file=stdout)
            if error is not None:
                logging.error(f"{name} processing failed: {error}")
                failed_steps.append(name)
            print(f"{name} processing complete ({time.time() - start:.0f} s)", file=stdout, flush=True)

    thread_start = threading.Thread.start

    def start(thread):
        """Threads that a tool starts (e.g. to read SIRIUS output) write into the tool's block too."""
        buffer = buffers.get(threading.get_ident())
        if buffer is not None:
            run = thread.run

            def run_into_buffer():
                buffers[threading.get_ident()] = buffer
                try:
                    run()
                finally:
                    buffers.pop(threading.get_ident(), None)
            thread.run = run_into_buffer
        thread_start(thread)

    print(f"Running at once: {', '.join(name for name, _ in tools)} "
          "(each tool's output is shown in one block when it finishes)", flush=True)
    sys.stdout, sys.stderr = _ToolStream(stdout, buffers), _ToolStream(stderr, buffers)
    for handler in handlers:
        handler.setStream(_ToolStream(handler.stream, buffers))
    threading.Thread.start = start
    try:
        with ThreadPoolExecutor(max_workers=len(tools)) as pool:
            futures = []
            for name, function in tools:
                print(f"{name} processing start", file=stdout, flush=True)
                futures.append(pool.submit(work, name, function))
            for future in futures:
                future.result()
    finally:
        threading.Thread.start = thread_start
        sys.stdout, sys.stderr = stdout, stderr
        for handler, stream in zip(handlers, old_streams):
            handler.setStream(stream)
