"""Load the pinned pre-tuning kernel for experiments only, with integrity checking."""

import hashlib
import importlib.util
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

REVISION = "02afaf26fd34e36753cfeef7d41b23d91e97dcb6"
DIGEST = "a2aaa3ca0986bb218dbf80424c565fcf9a7e6a3f42555736a68afd705fc385b5"


@contextmanager
def _load(name, digest):
    source = subprocess.check_output(
        ["git", "show", f"{REVISION}:engine/{name}.py"], cwd=Path(__file__).resolve().parents[1]
    )
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError("Unexpected baseline source")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "baseline.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location(f"_gpt_engine_baseline_{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            yield module
        finally:
            sys.modules.pop(spec.name, None)


@contextmanager
def previous():
    with _load("flash", DIGEST) as module:
        yield module.packed_attention


@contextmanager
def study_step():
    """Keep graph warmups identical to the original study across checkout updates."""
    from unittest.mock import patch

    from . import mixed_study

    with (
        _load("step", "27b231e45340da1a5521108aeab295c72f31ba657aa3159a4416868ffb811bd3") as module,
        patch.object(mixed_study, "TrainingStep", module.TrainingStep),
    ):
        yield
