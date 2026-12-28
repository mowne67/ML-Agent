"""Optional training libraries. Settings installs each into its own folder, beside this package."""
import json
import subprocess
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np

HOME = Path(__file__).parents[1] / "engines"   # the folder gui/engines.cjs installs into
_idle = []   # started workers waiting for their next network; importing PyTorch takes over a second


def torch_version():
    """What Settings installed, else PyTorch in this very environment, else None."""
    try:
        return (HOME / "pytorch" / "version.txt").read_text().strip()   # written last, so it means the install finished
    except OSError:
        return version("torch") if find_spec("torch") else None


def _python():
    own = HOME / "pytorch"
    return own / "bin" / "python" if (own / "version.txt").exists() else sys.executable


def _start():
    if not torch_version():
        raise RuntimeError("PyTorch is not installed. Add it in Settings, under Engines.")
    return subprocess.Popen([str(_python()), "-I", str(Path(__file__).with_name("torch_worker.py"))],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def train_torch(config, arrays):
    """Send 32-bit float arrays and get the network's weights back the same way.
    Threads that train side by side each get a worker."""
    worker = None
    while _idle and worker is None:
        try:
            worker = _idle.pop()
        except IndexError:   # another thread took the last one
            break
        if worker.poll() is not None:
            worker = None
    worker = worker or _start()
    try:
        try:
            worker.stdin.write(json.dumps({**config, "shapes": [array.shape for array in arrays]}).encode() + b"\n")
            for array in arrays:
                worker.stdin.write(array.tobytes())
            worker.stdin.flush()
        except BrokenPipeError:
            pass   # it died; the missing answer below says so
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError(f"PyTorch stopped unexpectedly (exit code {worker.wait()}). It may have run out of memory.")
        answer = json.loads(line)
        weights = [np.frombuffer(worker.stdout.read(4 * int(np.prod(shape))), np.float32).reshape(shape)
                   for shape in answer["shapes"]]
    except BaseException:
        worker.kill()
        worker.wait()
        raise
    _idle.append(worker)
    if "error" in answer:
        raise ValueError(answer["error"])
    return weights
