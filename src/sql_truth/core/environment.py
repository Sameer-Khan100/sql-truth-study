"""Record what the results were produced with."""

import platform
import sqlite3
from importlib.metadata import version

from sql_truth.core.config import (
    HUB_DATASET,
    HUB_REVISION,
    MODELS,
    RESULTS_DIR,
    SAMPLES,
    SEED,
    TEMPERATURE,
)

_PACKAGES = (
    "torch",
    "transformers",
    "sqlglot",
    "scikit-learn",
    "scipy",
    "numpy",
    "pandas",
    "matplotlib",
)


def write_environment(device: str) -> None:
    lines = [
        f"python {platform.python_version()} on {platform.system()} {platform.machine()}",
        f"sqlite {sqlite3.sqlite_version}",
        f"device {device}, seed {SEED}, one greedy query and {SAMPLES} samples "
        f"at temperature {TEMPERATURE}",
        "",
        *(f"{name}=={version(name)}" for name in _PACKAGES),
        "",
        f"questions: {HUB_DATASET} @ {HUB_REVISION}",
        *(f"model {spec.key}: {spec.hub_id} @ {spec.revision}" for spec in MODELS.values()),
    ]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "env.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
