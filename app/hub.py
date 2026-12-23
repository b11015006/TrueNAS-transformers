"""Which models are on disk and what they are, and a look at a Hub repo before downloading it."""

import json
import os
import urllib.parse
import urllib.request

from huggingface_hub import constants, get_token, scan_cache_dir, try_to_load_from_cache
from huggingface_hub.utils import filter_repo_objects

# Base URL for metadata lookups; "off" disables them. Uses plain HTTP so the
# HF_HUB_OFFLINE setting, which keeps model loading offline, stays in force.
HUB = os.environ.get("HUB_METADATA_URL", "https://huggingface.co").rstrip("/")


# Local pipelines: folders in $HF_HOME/local/<name> (for example one assembled from symlinks into
# the cache, or holding a pre-quantized component), picked as "local:<name>". A colon never
# appears in a Hub repo id, so these can't collide with one. Folders starting with "_" or "."
# (shared components) are not listed.
LOCAL_PREFIX = "local:"
LOCAL_DIR = os.path.join(constants.HF_HOME, "local")

# A diffusers modular pipeline's index. Only read for local folders: a Hub repo's modular index
# may name components in other repos.
MODULAR_INDEX = "modular_model_index.json"


def is_local(repo):
    return (repo or "").strip().startswith(LOCAL_PREFIX)


def local_path(repo):
    """The folder of a local:<name> id, or None if it isn't one (or the name is unsafe)."""
    if not is_local(repo):
        return None

    name = repo.strip()[len(LOCAL_PREFIX):].strip()
    if not name or "/" in name or "\\" in name or name.startswith((".", "_")):
        return None

    return os.path.join(LOCAL_DIR, name)


def local_repos():
    """local:<name> ids of the local folders that hold a model_index.json,
    modular_model_index.json or config.json."""
    try:
        names = sorted(os.listdir(LOCAL_DIR))
    except OSError:
        return []

    return [LOCAL_PREFIX + n for n in names if not n.startswith((".", "_"))
            and any(os.path.isfile(os.path.join(LOCAL_DIR, n, f))
                    for f in ("model_index.json", MODULAR_INDEX, "config.json"))]


def cached_repos():
    """Every model on disk: the Hub cache, then the local folders."""
    try:
        repos = sorted(r.repo_id for r in scan_cache_dir().repos if r.repo_type == "model")
    except Exception:  # no cache folder yet
        repos = []

    return repos + local_repos()


# Formats the app never loads; not downloaded.
IGNORE = ["*.h5", "*.msgpack", "*.ot", "*.tflite", "*.mlmodel", "*.onnx", "*.onnx_data",
          "onnx/*", "openvino/*", "coreml/*", "flax_model*", "tf_model*", "rust_model*"]

# Pickled weights, skipped when the repo has safetensors (the libraries prefer those).
PICKLED = ["*.bin", "*.pt", "*.pth", "*.ckpt"]


def ignored(files):
    """The patterns not to download from a repo with these files."""
    return IGNORE + (PICKLED if any(f.endswith(".safetensors") for f in files) else [])


def model_ref(repo):
    """What from_pretrained / pipeline() takes: the folder for a local id, else the repo id."""
    return local_path(repo) or repo


def cached_file(repo, filename):
    """Path of a file of a cached repo or local folder, or None if it isn't there."""
    if is_local(repo):
        path = local_path(repo)
        path = path and os.path.join(path, filename)
        return path if path and os.path.isfile(path) else None

    path = try_to_load_from_cache(repo, filename, revision=resolve_revision(repo))
    return path if isinstance(path, str) else None


def resolve_revision(repo):
    """The snapshot to read a cached repo at: None for refs/main, else the newest one. A repo
    downloaded at a fixed revision has snapshots but no refs/main."""
    root = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    if is_local(repo) or os.path.isfile(os.path.join(root, "refs", "main")):
        return None

    snaps = os.path.join(root, "snapshots")
    names = os.listdir(snaps) if os.path.isdir(snaps) else []
    return max(names, key=lambda d: os.path.getmtime(os.path.join(snaps, d)), default=None)


def _cached_json(repo, filename):
    path = cached_file(repo, filename)
    if path is None:
        return None

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cached_config(repo):
    """The cached config.json as a dict, or None."""
    return _cached_json(repo, "config.json")


def cached_info(repo):
    """What a cached repo is, or None if neither file is cached:
    {"library": "diffusers", "class_name"} from model_index.json (checked first: a
    diffusers repo keeps its parts' config.json files in subfolders), or for a local folder
    from modular_model_index.json (then with "blocks", its pipeline blocks class), or
    {"library": "transformers", "architectures", "model_type"} from config.json."""
    index = _cached_json(repo, "model_index.json")
    if index is not None:
        return {"library": "diffusers", "class_name": index.get("_class_name")}

    index = _cached_json(repo, MODULAR_INDEX) if is_local(repo) else None
    if index is not None:
        return {"library": "diffusers", "class_name": index.get("_class_name"),
                "blocks": index.get("_blocks_class_name")}

    config = cached_config(repo)
    if config is not None:
        return {"library": "transformers", "architectures": config.get("architectures") or [],
                "model_type": config.get("model_type")}

    return None


def about(repo, revision=None):
    """One line on a Hub repo before downloading it: its download size, and whether the app can
    run it (a complete diffusers pipeline or transformers model)."""
    if HUB == "off":
        return ""

    url = f"{HUB}/api/models/{urllib.parse.quote(repo, safe='/')}"
    if revision:
        url += "/revision/" + urllib.parse.quote(revision, safe="")

    token = get_token()  # needed for private repos
    req = urllib.request.Request(url + "?blobs=true",
                                 headers={"Authorization": f"Bearer {token}"} if token else {})

    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            meta = json.load(r)
    except (OSError, ValueError) as e:
        return f"Could not look up `{repo}`: {e}"

    sizes = {f["rfilename"]: f.get("size") or 0 for f in meta.get("siblings") or []}
    size = sum(sizes[f] for f in filter_repo_objects(sizes, ignore_patterns=ignored(sizes)))

    needed = {"diffusers": "model_index.json", "transformers": "config.json"}
    runs = needed.get(meta.get("library_name")) in sizes

    return (f"`{repo}`: {size / 1e9:.1f} GB to download. "
            + ("" if runs else "**This app can't run it**: not a complete transformers or "
                               "diffusers model. ")
            + ("Gated: accept its license on the Hub first." if meta.get("gated") else ""))
