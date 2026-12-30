"""Portable, version-specific deployment exports."""
import json
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

from . import serving


def bundle(folder, card, dest):
    packages = ["fastapi", "uvicorn", "scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl"]
    schema = json.loads((folder / "schema.json").read_text())
    family = schema.get("model")
    # Versions registered before the schema listed them name only their own family.
    packages += schema.get("packages") or [family] * (family in ("xgboost", "lightgbm", "catboost"))
    requirements = "".join(f"{name}=={version(name)}\n" for name in packages)
    if family == "custom":
        requirements += f"cloudpickle=={version('cloudpickle')}\n# Add the packages your own component imports.\n"
    docker = f"""FROM python:{sys.version_info.major}.{sys.version_info.minor}-slim
WORKDIR /app
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=65534:65534 serving.py manifest.json schema.json baseline.json predictor.joblib requirements.lock ./
COPY mlagent/ ./mlagent/
USER 65534:65534
EXPOSE 8000
CMD ["uvicorn", "serving:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
"""
    public = {k: card[k] for k in ("name", "version", "task", "target", "hashes", "created")}
    instructions = """# MLAgent inference service

Use trusted bundles only. The predictor contains executable Python objects.
Set MLAGENT_TOKEN to a strong random value. Keep it out of the image.
For local use with Docker, run the following from the extracted folder.

    export MLAGENT_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
    docker build -t mlagent-api .
    docker run --rm -p 127.0.0.1:8000:8000 -e MLAGENT_TOKEN mlagent-api

Or install requirements.txt in a clean Python environment and run
`uvicorn serving:create_app --factory --port 8000` with MLAGENT_TOKEN set.
GET /health is public. GET /schema and POST /predict require an Authorization
header containing Bearer followed by your token. Send 1–1000 rows per request.
In the reply, `probability` is the chance of `outcome`. `confidence` is the chance
of whatever was predicted, which a reviewed cut-off can put under one half.

    curl -H "Authorization: Bearer $MLAGENT_TOKEN" -H 'Content-Type: application/json' --data @example.json http://127.0.0.1:8000/predict

Use TLS and access controls for deployment outside your machine. This
standalone service does not report traffic back to the desktop application.
"""
    from .production import example
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in card["hashes"]:
            archive.write(folder / name, name)
        archive.write(Path(serving.__file__), "serving.py")
        archive.writestr("manifest.json", json.dumps(public, indent=2))
        archive.writestr("example.json", json.dumps(example(schema, json.loads((folder / "baseline.json").read_text())), indent=2))
        archive.writestr("Dockerfile", docker)
        archive.writestr("mlagent/__init__.py", "")
        archive.write(Path(__file__).with_name("models.py"), "mlagent/models.py")
        archive.write(Path(__file__).with_name("features.py"), "mlagent/features.py")
        archive.write(Path(__file__).with_name("text.py"), "mlagent/text.py")
        archive.writestr(".dockerignore", "*\n!mlagent/\n!mlagent/**\n!Dockerfile\n!requirements.txt\n!serving.py\n!manifest.json\n"
                         "!schema.json\n!baseline.json\n!predictor.joblib\n!requirements.lock\n")
        archive.writestr("requirements.txt", requirements)
        archive.writestr("README.md", instructions)


def onnx_model(folder, card, dest):
    import numpy as np
    import onnxruntime as ort
    import pandas as pd
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    runtime = serving.Runtime(folder, card["hashes"])
    if card.get("decision") or runtime.schema.get("model") == "custom":
        raise ValueError("ONNX export covers neither a reviewed threshold or calibration nor local Python "
                         "components. Use the FastAPI bundle for this version.")
    if runtime.schema.get("features"):
        raise ValueError("Export feature sets with FastAPI to preserve preprocessing.")
    if runtime.schema.get("model") == "ensemble":
        raise ValueError("ONNX export covers one pipeline. Use the FastAPI bundle for an ensemble.")
    used = [c for c in runtime.schema["columns"] if c["used"]]
    if not used or any(c["dtype"] != "numeric" for c in used):
        raise ValueError("ONNX export supports numeric pipelines only. Use the FastAPI bundle for this model.")
    # Only the fitted numeric transformer is needed. Avoid exporting the empty categorical branch.
    from sklearn.pipeline import Pipeline
    model = runtime.model
    estimator = model.named_steps["model"]
    if hasattr(estimator, "plain"):
        # The converter looks estimators up by exact type.
        import copy
        estimator = copy.copy(estimator)
        estimator.__class__ = estimator.plain
    pipe = Pipeline([("pre", model.named_steps["pre"].named_transformers_["num"]), ("model", estimator)])
    sample = np.array([[c[k] for c in used] for k in ("min", "max")], dtype=np.float32)
    sample = np.vstack((sample, sample.mean(axis=0)))
    try:
        graph = convert_sklearn(pipe, initial_types=[("features", FloatTensorType([None, len(used)]))],
                                target_opset=17)
        graph.metadata_props.add(key="feature_names", value=json.dumps([c["name"] for c in used]))
        blob = graph.SerializeToString()
        session = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
        actual = session.run(None, {"features": sample})[0].reshape(-1)
        expected = model.predict(pd.DataFrame(sample, columns=[c["name"] for c in used]))
        if card["task"] == "classification":
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    except Exception as exc:
        raise ValueError(f"ONNX conversion or prediction check failed. Use the FastAPI bundle. {exc}") from exc
    dest.write_bytes(blob)
