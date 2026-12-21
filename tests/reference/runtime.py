"""Local runtime setup shared by the caption and review scripts."""

import importlib.metadata
import os
from pathlib import Path
import shutil
import sys
import tempfile
import atexit

_dll_directory = None
_tqdm_overlay = None


def prepare_transformers():
    global _tqdm_overlay
    # The model is cached. Avoid network HEAD requests on every run.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    try:
        import tqdm  # noqa: F401
        importlib.metadata.version("tqdm")
    except (ImportError, importlib.metadata.PackageNotFoundError):
        # This conda env lacks tqdm, while the base conda install has it.
        # Expose only tqdm: adding all base site-packages also exposes
        # incompatible packages such as its scikit-learn build.
        base_site = Path(sys.prefix).parents[1] / "Lib" / "site-packages"
        metadata = next(base_site.glob("tqdm-*.dist-info"), None)
        if not (base_site / "tqdm").is_dir() or metadata is None:
            raise RuntimeError(
                "tqdm is missing from the whisper environment and base conda install"
            )
        _tqdm_overlay = Path(tempfile.mkdtemp(prefix="breeze-tqdm-"))
        shutil.copytree(base_site / "tqdm", _tqdm_overlay / "tqdm")
        shutil.copytree(metadata, _tqdm_overlay / metadata.name)
        atexit.register(shutil.rmtree, _tqdm_overlay, ignore_errors=True)
        sys.path.insert(0, str(_tqdm_overlay))
        import tqdm  # noqa: F401
        importlib.metadata.version("tqdm")


def prepare_ctranslate2():
    global _dll_directory
    prepare_transformers()
    if os.name == "nt":
        torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
        if torch_lib.is_dir():
            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ["PATH"]
            _dll_directory = os.add_dll_directory(str(torch_lib))
