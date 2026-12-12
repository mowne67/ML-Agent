"""Developer tools subprocess. Runs only on explicit user request."""
import ast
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

    sys.stdout, sys.stderr = Stream(False), Stream(True)
    namespace = {"__name__": "__main__"}
    sys.path.insert(0, os.getcwd())
    for line in channel:
        cell = json.loads(line)
        failed = False
        try:
            filename = f"<cell {cell['count']}>"
            tree = ast.parse(cell["source"], filename)
            expr = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            exec(compile(tree, filename, "exec"), namespace)
            if expr:
                result = eval(compile(ast.Expression(expr.value), filename, "eval"), namespace)
                if result is not None and not cell["source"].rstrip().endswith(";"):
                    namespace["_"] = result
                    print(repr(result))
        except BaseException:
            traceback.print_exc()
            failed = True
        sys.stdout.flush()
        sys.stderr.flush()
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
