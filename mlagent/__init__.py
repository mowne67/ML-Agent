import os

# Set before scikit-learn loads OpenMP. Its idle threads spin for 200 ms by default and
# starve the working ones whenever anything else is using the machine: a one-second
# gradient-boosting fit took over a minute beside another job. Explicit settings win.
# ponytail: a fixed cap of four threads. Scale it with the table if large fits need more.
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_NUM_THREADS", str(min(4, os.cpu_count() or 1)))
# ONNX Runtime reports usage to Microsoft and stores a device ID unless this is set before it loads.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

from .controller import RunConfig, run
from .planner import ExperimentPlan, FakePlanner

__all__ = ["RunConfig", "run", "ExperimentPlan", "FakePlanner"]
