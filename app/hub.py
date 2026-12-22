"""What a repo is, without its weights: from the local cache, or from the Hub's metadata API.

The app never downloads weights. For a repo that isn't cached it asks the Hub API
for the task tag, architectures and parameter count (one small JSON request), so
the picker can show the task and the memory it would need before anyone fetches it.
"""

import json
import os
import urllib.error
import urllib.parse
import urllib.request

from huggingface_hub import constants, get_token, try_to_load_from_cache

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


def model_ref(repo):
    """What from_pretrained / pipeline() takes: the folder for a local id, else the repo id."""
    return local_path(repo) or repo


def cached_file(repo, filename, revision=None):
    """Path of a file of a cached repo or local folder, or None if it isn't there."""
    if is_local(repo):
        path = local_path(repo)
        path = path and os.path.join(path, filename)
        return path if path and os.path.isfile(path) else None
    path = try_to_load_from_cache(repo, filename, revision=resolve_revision(repo, revision))
    return path if isinstance(path, str) else None


def resolve_revision(repo, revision=None):
    """The revision to read a cached repo at: the one given, else refs/main, else the
    newest snapshot. A cache copied without its refs/ folders has snapshots but no
    refs/main, and every lookup at the default revision then misses although the files
    are there; offline, a snapshot's commit hash finds them."""
    revision = (revision or "").strip() or None
    if revision or not repo or is_local(repo):
        return revision
    root = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.strip().replace("/", "--"))
    if os.path.isfile(os.path.join(root, "refs", "main")):
        return None
    snaps = os.path.join(root, "snapshots")
    try:
        names = [d for d in os.listdir(snaps) if os.path.isdir(os.path.join(snaps, d))]
    except OSError:
        return None
    return max(names, key=lambda d: os.path.getmtime(os.path.join(snaps, d))) if names else None


def is_downloaded(repo):
    """True if the cache holds any snapshot of the repo, usable by this app or not (or the
    local folder exists)."""
    if is_local(repo):
        return bool(local_path(repo)) and os.path.isdir(local_path(repo))
    snaps = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.strip().replace("/", "--"),
                         "snapshots")
    try:
        return any(os.scandir(snaps))
    except OSError:
        return False


def _cached_json(repo, filename, revision=None):
    path = cached_file(repo, filename, revision)
    if path is None:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cached_config(repo, revision=None):
    """The cached config.json as a dict, or None."""
    return _cached_json(repo, "config.json", revision)


def cached_info(repo, revision=None):
    """What a cached repo is, or None if neither file is cached:
    {"library": "diffusers", "class_name"} from model_index.json (checked first: a
    diffusers repo keeps its parts' config.json files in subfolders), or for a local folder
    from modular_model_index.json (then with "blocks", its pipeline blocks class), or
    {"library": "transformers", "architectures", "model_type", "auto_map"} from config.json."""
    index = _cached_json(repo, "model_index.json", revision)
    if index is not None:
        return {"library": "diffusers", "class_name": index.get("_class_name")}
    index = _cached_json(repo, MODULAR_INDEX) if is_local(repo) else None
    if index is not None:
        return {"library": "diffusers", "class_name": index.get("_class_name"),
                "blocks": index.get("_blocks_class_name")}
    config = cached_config(repo, revision)
    if config is not None:
        return {"library": "transformers", "architectures": config.get("architectures") or [],
                "model_type": config.get("model_type"), "auto_map": config.get("auto_map")}
    return None


def remote_info(meta):
    """The same shape as cached_info() from Hub metadata; library None if it is neither."""
    cfg = meta.get("config") or {}
    lib = meta.get("library_name")
    if lib == "diffusers" or "diffusers" in cfg:
        return {"library": "diffusers",
                "class_name": (cfg.get("diffusers") or {}).get("_class_name")}
    if lib == "transformers" or cfg.get("architectures") or cfg.get("model_type") \
            or meta.get("transformersInfo"):
        return {"library": "transformers", "architectures": cfg.get("architectures") or [],
                "model_type": cfg.get("model_type"), "auto_map": cfg.get("auto_map")}
    return {"library": None}


def remote(repo, revision=None, timeout=10):
    """Hub metadata for a repo: pipeline_tag, config, transformersInfo, safetensors, gated."""
    if HUB == "off":
        raise RuntimeError("Hub lookups are off (HUB_METADATA_URL=off)")
    path = urllib.parse.quote(repo, safe="/")
    if revision:
        path += "/revision/" + urllib.parse.quote(revision, safe="")
    fields = ["pipeline_tag", "config", "transformersInfo", "safetensors", "gated", "library_name",
              "tags", "siblings"]
    url = f"{HUB}/api/models/{path}?" + "&".join(f"expand[]={f}" for f in fields)
    headers = {"User-Agent": "truenas-transformers"}
    token = get_token()  # $HF_HOME/token or HF_TOKEN, if present: private repos' metadata
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (401, 404):
            raise RuntimeError(f"{repo} isn't on the Hub, or is private") from None
        raise RuntimeError(f"Hub lookup failed: HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(f"Hub lookup failed: {getattr(e, 'reason', e)}") from None


def size_note(meta):
    """'1.54 B parameters (BF16), about 3.1 GB in float16' from safetensors metadata."""
    params = (meta.get("safetensors") or {}).get("parameters") or {}
    total = sum(params.values())
    if not total:
        return ""
    dtypes = ", ".join(sorted(params))
    return (f"{total / 1e9:.2f} B parameters ({dtypes}), "
            f"about {total * 2 / 1e9:.1f} GB in float16")


# The file at the repo root that each library's from_pretrained / pipeline() loads from.
ROOT_FILE = {"diffusers": "model_index.json", "transformers": "config.json"}


def unsupported(meta):
    """Why the app can't run a repo, from Hub metadata; "" if it can. The app runs complete
    repos only: a diffusers pipeline needs model_index.json at the root (not a component
    folder, a modular pipeline or a single-file checkpoint), a transformers model config.json."""
    library = remote_info(meta)["library"]
    if library:
        files = {s.get("rfilename") for s in meta.get("siblings") or []}
        need = ROOT_FILE[library]
        if files and need not in files:
            return (f"Not a complete {library} repo (no `{need}` at its root; component "
                    "folders, modular pipelines and single-file checkpoints aren't supported)")
        return ""
    lib = meta.get("library_name")
    tags = [t for t in meta.get("tags") or [] if not t.startswith(("arxiv:", "license:", "region:"))]
    why = f"library `{lib}`" if lib else "no transformers or diffusers config"
    return f"Not a transformers or diffusers model ({why}; tags: {', '.join(tags[:6]) or 'none'})"
