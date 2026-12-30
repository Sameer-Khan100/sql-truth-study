"""Settings that define the study. Everything a reader may want to change is here."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"
DATABASES_DIR = RAW_DIR / "databases"
RUNS_DIR = RAW_DIR / "runs"  # raw model output and query results, git-ignored
SPLIT_FILE = ROOT / "data" / "split.json"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

SEED = 42

# Data. The databases come from the authors' package of July 2025 (the Google Drive link in their
# readme), the questions from their Hugging Face page.
PACKAGE_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=13VLWIwpw5E3d5DUkMvzw7hvHE67a4XkG&export=download&confirm=t"
)
PACKAGE_MD5 = "d229472fcd8115c6408f88eb29ff95c9"
HUB_DATASET = "birdsql/bird_mini_dev"
HUB_REVISION = "5b256b5a9c17478f06ed6912612e9a14d17065c8"
QUESTION_FILES = {
    "2025": "archive/bird_mini_dev_2025-07-04/data/mini_dev_sqlite-00000-of-00001.json",
    "2026": "data/mini_dev_sqlite.jsonl",
}
SCHEMA_FILE = "baseline_inference/schemas/sqlite.json"

# Split by database. Both halves need enough questions in both releases.
TEST_DATABASES = 5
MIN_TEST_QUESTIONS = 200


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hub_id: str
    revision: str


MODELS = {
    "3b": ModelSpec(
        "3b", "Qwen/Qwen2.5-Coder-3B-Instruct", "488639f1ff808d1d3d0ba301aef8c11461451ec5"
    ),
    "1.5b": ModelSpec(
        "1.5b", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "2e1fd397ee46e1388853d2af2c993145b0f1098a"
    ),
}

# Main run. The release was chosen by the rule in the report, not by any method result.
MAIN_MODEL = "3b"
MAIN_RELEASE = "2025"

# Generation: one greedy query per question, plus sampled versions for the agreement method.
SAMPLES = 5
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 400
PROMPT_CHUNK = 512  # tokens read at once
MEMORY_LIMIT_GB = 9.0

# Execution
QUERY_TIMEOUT_S = 30.0  # the limit used by the BIRD evaluation
REFERENCE_TIMEOUT_S = 900.0  # two reference queries are slow, and a cut-off one cannot judge
CHECK_TIMEOUT_S = 10.0
MAX_ROWS = 500_000
WORKERS = 4

# Evaluation
BOOTSTRAP_ROUNDS = 10_000
PERMUTATION_ROUNDS = 10_000
MIN_CORRECT_IN_CHART = 20  # a curve over fewer correct answers says nothing
