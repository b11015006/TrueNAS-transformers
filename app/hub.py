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

from huggingface_hub import try_to_load_from_cache

# Base URL for metadata lookups; "off" disables them. Uses plain HTTP so the
# HF_HUB_OFFLINE setting, which keeps model loading offline, stays in force.
HUB = os.environ.get("HUB_METADATA_URL", "https://huggingface.co").rstrip("/")


def _cached_json(repo, filename, revision=None):
    path = try_to_load_from_cache(repo, filename, revision=revision)
    if not isinstance(path, str):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cached_config(repo, revision=None):
    """The cached config.json as a dict, or None."""
    return _cached_json(repo, "config.json", revision)


def cached_info(repo, revision=None):
    """What a cached repo is, or None if neither file is cached:
    {"library": "diffusers", "class_name"} from model_index.json (checked first: a
    diffusers repo keeps its parts' config.json files in subfolders), or
    {"library": "transformers", "architectures", "model_type", "auto_map"} from config.json."""
    index = _cached_json(repo, "model_index.json", revision)
    if index is not None:
        return {"library": "diffusers", "class_name": index.get("_class_name")}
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
              "tags"]
    url = f"{HUB}/api/models/{path}?" + "&".join(f"expand[]={f}" for f in fields)
    req = urllib.request.Request(url, headers={"User-Agent": "truenas-transformers"})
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


def unsupported(meta):
    """Why the app can't run a repo, from Hub metadata; "" if it can."""
    if remote_info(meta)["library"]:
        return ""
    lib = meta.get("library_name")
    tags = [t for t in meta.get("tags") or [] if not t.startswith(("arxiv:", "license:", "region:"))]
    why = f"library `{lib}`" if lib else "no transformers or diffusers config"
    return f"Not a transformers or diffusers model ({why}; tags: {', '.join(tags[:6]) or 'none'})"
