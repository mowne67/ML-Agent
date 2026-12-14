"""Developer tools subprocess. Runs only on explicit user request."""
import io
import json
import os
import sys
import traceback
from threading import Lock


def notebook():
    # Control traffic uses a separate descriptor so arbitrary stdout is just text.
    channel = os.fdopen(3, "rb")
    lock = Lock()

    def send(message):
        data = memoryview(json.dumps(message).encode() + b"\n")
        with lock:
            while data:
                data = data[os.write(3, data):]

    # Keep Python output ordered with completion messages even for very short cells.
    class Stream(io.TextIOBase):
        def __init__(self, stderr):
            self.stderr = stderr

        def writable(self):
            return True

        def write(self, text):
            if text:
                send({"data": text[-100_000:], "stderr": self.stderr})
            return len(text)

    import base64
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.core.displayhook import DisplayHook
    from IPython.core.displaypub import DisplayPublisher
    from traitlets import Type

    from html.parser import HTMLParser

    class Table(HTMLParser):
        """Extract text only. Never pass user HTML to the renderer."""
        def __init__(self):
            super().__init__()
            self.rows = []
            self.cell = False

        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self.full = len(self.rows) >= 101
                if not self.full:
                    self.rows.append([])
            if tag in ("th", "td") and self.rows and not self.full and len(self.rows[-1]) < 50:
                self.rows[-1].append("")
                self.cell = True

        def handle_endtag(self, tag):
            if tag in ("th", "td"):
                self.cell = False

        def handle_data(self, value):
            if self.cell:
                self.rows[-1][-1] = (self.rows[-1][-1] + value)[:500]

    def output(data):
        html = data.get("text/html")
        if isinstance(html, str) and "<table" in html and len(html) < 500_000:
            table = Table()
            table.feed(html)
            if table.rows:
                send({"rich": {"application/vnd.mlagent.table+json": table.rows}})
        png = data.get("image/png")
        if isinstance(png, bytes):
            png = base64.b64encode(png).decode("ascii")
        if png and len(png) <= 2_000_000:
            send({"rich": {"image/png": png}})
        elif "text/plain" in data:
            print(data["text/plain"])

    class Publisher(DisplayPublisher):
        def publish(self, data, **kwargs):
            output(data)

    class Hook(DisplayHook):
        def write_output_prompt(self):
            pass

        def write_format_data(self, format_dict, md_dict=None):
            output(format_dict)

        def finish_displayhook(self):
            self._is_active = False

    class Kernel(InteractiveShell):
        displayhook_class = Type(Hook)
        display_pub_class = Type(Publisher)

        def enable_gui(self, gui=None):
            if gui not in (None, "inline", "agg"):
                raise ValueError("Use %matplotlib inline.")

    sys.path.insert(0, os.getcwd())
    os.environ["MPLBACKEND"] = "Agg"
    shell = Kernel.instance(colors="nocolor", history_load_length=0)
    shell.history_manager.enabled = False
    sys.stdout, sys.stderr = Stream(False), Stream(True)
    shell.Completer.use_jedi = False   # completes from the live namespace, with no parser to wait on

    def answer(ask):
        """Editor questions about the live session. They arrive between cells only."""
        import reprlib
        from types import FunctionType, ModuleType
        if ask["ask"] == "complete":
            text, matches = shell.Completer.complete(line_buffer=ask["line"], cursor_pos=len(ask["line"]))
            return {"text": text, "matches": matches[:200]}
        if ask["ask"] == "variables":
            rows = []
            for name, value in list(shell.user_ns.items()):
                if name.startswith("_") or name in shell.user_ns_hidden or isinstance(value, (ModuleType, FunctionType, type)):
                    continue
                kind = type(value)
                try:
                    shape = getattr(value, "shape", None)
                    size = " × ".join(map(str, shape)) if isinstance(shape, tuple) else str(len(value)) if hasattr(value, "__len__") else ""
                    preview = reprlib.repr(value)[:200]
                except Exception:   # a user object may fail to describe itself
                    size, preview = "", ""
                rows.append({"name": name, "type": kind.__name__, "size": size, "preview": preview,
                             "frame": kind.__module__.split(".")[0] == "pandas" and kind.__name__ in ("DataFrame", "Series")})
            return rows[:300]
        import pandas as pd
        value = shell.user_ns[ask["name"]]
        frame = value.to_frame() if isinstance(value, pd.Series) else value
        if not isinstance(frame, pd.DataFrame):
            raise ValueError("Choose a DataFrame.")
        if not isinstance(frame.index, pd.RangeIndex):
            frame = frame.reset_index()   # keep group keys and labels as columns
        frame.to_parquet(ask["path"], index=False)
        return len(frame)

    for line in channel:
        cell = json.loads(line)
        if "ask" in cell:
            try:
                send({"reply": cell["id"], "result": answer(cell)})
            except BaseException as exc:
                send({"reply": cell["id"], "error": str(exc)[:500] or type(exc).__name__})
            continue
        failed = True
        try:
            result = shell.run_cell(cell["source"], store_history=True)
            failed = not result.success
            if "matplotlib.pyplot" in sys.modules:
                import matplotlib.pyplot as plt
                for number in plt.get_fignums():
                    figure = plt.figure(number)
                    buffer = io.BytesIO()
                    figure.savefig(buffer, format="png", bbox_inches="tight")
                    output({"image/png": buffer.getvalue(), "text/plain": "Plot exceeds 2 MB."})
                    plt.close(figure)
        except BaseException:
            traceback.print_exc()
            failed = True
        send({"failed": failed})


def terminal():
    import fcntl
    import pty
    import select
    import signal
    import struct
    import termios

    pid, master = pty.fork()
    if not pid:
        shell = os.environ.get("SHELL") or "/bin/sh"
        os.execl(shell, shell, "-i")
    pending = b""
    try:
        while True:
            readable, _, _ = select.select([master, 0], [], [])
            if master in readable:
                try:
                    data = os.read(master, 16384)
                except OSError:
                    break
                if not data:
                    break
                sys.stdout.buffer.write(data)
            if 0 in readable:
                data = os.read(0, 16384)
                if not data:
                    break
                pending += data
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    msg = json.loads(line)
                    if "rows" in msg:
                        size = struct.pack("HHHH", msg["rows"], msg["cols"], 0, 0)
                        fcntl.ioctl(master, termios.TIOCSWINSZ, size)
                    else:
                        chunk = msg["data"].encode()
                        while chunk:
                            chunk = chunk[os.write(master, chunk):]
    finally:
        os.close(master)
        try:
            os.kill(pid, signal.SIGHUP)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)


if __name__ == "__main__":
    (terminal if sys.argv[1] == "terminal" else notebook)()
