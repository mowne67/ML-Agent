"""Optional training libraries and models. Settings installs each into its own folder, beside this package."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np

HOME = Path(__file__).parents[1] / "engines"   # the folder gui/engines.cjs installs into
_idle = []   # started workers waiting for their next network; importing PyTorch takes over a second


# The model behind text embeddings, as its authors publish it: the exact revision, and what the files must be.
ENCODER = "all-MiniLM-L6-v2 1110a243"
SOURCE = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
FILES = {"model.onnx": ("onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
         "tokenizer.json": ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037")}


def _installed(engine, *packages):
    """What Settings installed, else the packages in this very environment, else None."""
    try:
        return (HOME / engine / "version.txt").read_text().strip()   # written last, so it means the install finished
    except OSError:
        return version(packages[0]) if all(find_spec(p) for p in packages) else None


def torch_version():
    return _installed("pytorch", "torch")


def text_version():
    return _installed("text", "transformers", "torch", "onnx")


def encoder_version():
    return f"{ENCODER}, onnxruntime {version('onnxruntime')}" if all((HOME / "embeddings" / f).is_file() for f in FILES) else None


# What a run records about the engines behind a model, and what is here now.
INSTALLED = {"torch": lambda: torch_version(), "transformers": lambda: text_version(), "encoder": lambda: encoder_version()}
NAMES = {"torch": "PyTorch", "transformers": "Text models", "encoder": "Text embeddings"}


def fetch_encoder():
    """Download the embedding model. Each file gets its name only once it is complete and is the one we know."""
    import requests
    folder = HOME / "embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in FILES.items():
        if (folder / name).is_file():
            continue
        part, sha = folder / (name + ".part"), hashlib.sha256()
        with requests.get(SOURCE + remote, stream=True, timeout=60) as answer, part.open("wb") as stream:
            answer.raise_for_status()
            for chunk in answer.iter_content(1 << 20):
                sha.update(chunk)
                stream.write(chunk)
        if sha.hexdigest() != expected:
            part.unlink()
            raise ValueError(f"{name} is not the file MLAgent expects. Try again later.")
        part.replace(folder / name)
    (folder / "version.txt").write_text(encoder_version())   # how the app knows, whoever asked for the download


@lru_cache(1)
def encoder():
    from .text import Encoder
    if not encoder_version():
        raise RuntimeError("Text embeddings are not installed. Add them in Settings, under Engines.")
    folder = HOME / "embeddings"
    return Encoder((folder / "model.onnx").read_bytes(), (folder / "tokenizer.json").read_text())


def _text(request):
    """One request to text_worker.py. Loading a language model takes seconds and using it takes longer,
    so every request has a process of its own."""
    if not text_version():
        raise RuntimeError("Text models are not installed. Add them in Settings, under Engines.")
    own = HOME / "text"
    ours = (own / "version.txt").exists()
    # Nothing about this computer or its owner goes along with a download.
    env = {**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "TOKENIZERS_PARALLELISM": "false",
           **({"HF_HOME": str(own / "models")} if ours else {})}
    done = subprocess.run([str(own / "bin" / "python") if ours else sys.executable, "-I",
                           str(Path(__file__).with_name("text_worker.py"))],
                          input=json.dumps(request), stdout=subprocess.PIPE, text=True, env=env)
    if not done.stdout:
        raise RuntimeError(f"The text model stopped unexpectedly (exit code {done.returncode}). It may have run out of memory.")
    answer = json.loads(done.stdout)
    if "error" in answer:
        raise ValueError(answer["error"])
    return answer


def train_text(settings):
    """Train the small language model further. Returns it as ONNX, with its tokenizer."""
    with tempfile.TemporaryDirectory() as folder:
        answer = _text({**settings, "do": "train", "folder": folder})
        return Path(answer["model"]).read_bytes(), Path(answer["tokenizer"]).read_text()


def apply_text(job, texts, options):
    """What a ready-made model says about each text: the new columns, and the model that filled them."""
    answer = _text({"do": job, "texts": texts, "options": options})
    return answer["rows"], answer["model"]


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
