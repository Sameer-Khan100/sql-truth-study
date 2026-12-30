"""Fetch the databases and both question releases, and verify the package checksum."""

import hashlib
import shutil
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download

from sql_truth.core.config import (
    DATABASES_DIR,
    HUB_DATASET,
    HUB_REVISION,
    PACKAGE_MD5,
    PACKAGE_URL,
    QUESTION_FILES,
    RAW_DIR,
    SCHEMA_FILE,
)


def _md5(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def _fetch_package() -> Path:
    path = RAW_DIR / "download" / "minidev.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or _md5(path) != PACKAGE_MD5:
        command = ["curl", "-fL", "--retry", "10", "-C", "-", "-o", str(path), PACKAGE_URL]
        subprocess.run(command, check=True)
    if _md5(path) != PACKAGE_MD5:
        raise RuntimeError(f"{path} is damaged, delete it and try again")
    return path


def download() -> int:
    """Return the number of databases that are ready."""
    for name in (*QUESTION_FILES.values(), SCHEMA_FILE):
        cached = hf_hub_download(HUB_DATASET, name, revision=HUB_REVISION, repo_type="dataset")
        target = RAW_DIR / "questions" / Path(name).name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)
    with zipfile.ZipFile(_fetch_package()) as package:
        for member in package.infolist():
            path = PurePosixPath(member.filename)
            if path.suffix != ".sqlite" or "__MACOSX" in path.parts:
                continue
            target = DATABASES_DIR / path.name  # only the file name, never the archive's own path
            if target.exists() and target.stat().st_size == member.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(member) as source, target.open("wb") as copy:
                shutil.copyfileobj(source, copy)
    return len(list(DATABASES_DIR.glob("*.sqlite")))
