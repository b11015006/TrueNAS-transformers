"""transformers adapter: pipeline(task, model=repo), options from the pipeline classes.

Options come from each pipeline's __call__ docstring ("Args:"), its _sanitize_parameters
signature, and the class docstring for descriptions. Dict options have their keys from
the model's generate() and GenerationConfig (generate_kwargs) or the tokenizer's
__call__ (tokenizer kwargs).
"""

import importlib
import inspect
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
import transformers
from huggingface_hub import try_to_load_from_cache
from transformers import GenerationConfig, pipeline
from transformers.pipelines import SUPPORTED_TASKS

import fields
import hub
import manifest
import media
import outputs
from backends import whisper

OUT_DIR = Path(os.environ.get("GRADIO_TEMP_DIR", tempfile.gettempdir())) / "outputs"
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

# Starting options shown when a task is picked.
PRESETS = {
    "automatic-speech-recognition": {
        "return_timestamps": True,
        "generate_kwargs": {
            "language": "zh", "task": "transcribe",
            "condition_on_prev_tokens": False, "temperature": 0.0,
            "no_speech_threshold": 0.6, "logprob_threshold": -1.0,
            "compression_ratio_threshold": 2.4,
        },
    },
    "zero-shot-classification": {"candidate_labels": []},
    "zero-shot-image-classification": {"candidate_labels": []},
    "zero-shot-audio-classification": {"candidate_labels": []},
    "zero-shot-object-detection": {"candidate_labels": []},
    "table-question-answering": {"table": {}},
}


def presets(task):
    return dict(PRESETS.get(task, {}))


@lru_cache
def pipeline_class(task):
    impl = SUPPORTED_TASKS[task]["impl"]
    if not isinstance(impl, str):
        return impl
    module, name = impl.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


@lru_cache
def options(task):
    """Documented call options for a task: {name: {"type", "help"}}, inputs excluded."""
    cls = pipeline_class(task)
    call = list(inspect.signature(cls.__call__).parameters.values())[1:]
    taken = {kw for kw, _ in manifest.input_spec("transformers", task) if kw}
    if call and call[0].kind in (call[0].POSITIONAL_ONLY, call[0].POSITIONAL_OR_KEYWORD):
        taken.add(call[0].name)  # the main input: inputs, text_inputs, sequences, image...
    taken |= {"self", "args", "kwargs", "inputs", "images", "image", "audios", "videos"}
    docs = fields.parse_args_doc(inspect.getdoc(cls.__call__))
    found = {n: d for n, d in docs.items() if n not in taken}
    for p in list(inspect.signature(cls._sanitize_parameters).parameters.values())[1:]:
        if p.name in taken or p.name in found:
            continue
        if p.kind is p.VAR_KEYWORD and p.name not in docs:
            continue
        default = "" if p.default is p.empty else f"defaults to {p.default!r}"
        found[p.name] = {"type": default, "help": ""}
    # Options documented only on the class (often the __init__ arguments) get their
    # description, and their type when the signature gave none, from there.
    class_docs = fields.parse_args_doc(inspect.getdoc(cls))
    for name, d in found.items():
        extra = class_docs.get(name)
        if extra and not d["help"]:
            d["help"] = extra["help"]
            if not d["type"] or d["type"] == "defaults to None":
                d["type"] = extra["type"]
    return found


@lru_cache
def _fields(task):
    pre = PRESETS.get(task, {})
    out = []
    for name, d in options(task).items():
        kind, choices, default = fields.parse_type(d["type"])
        out.append(fields.spec(name, kind, default, pre.get(name), d["help"], d["type"],
                               name in pre, choices))
    return out


def option_specs(task, repo=None, revision=None):
    """Option field specs for a task (the same for every model of the task)."""
    return _fields(task)


# Dict options: keys from the model's own documentation.
GENERATE_SKIP = {
    "inputs", "input_ids", "input_features", "input_values", "pixel_values", "attention_mask",
    "generation_config", "logits_processor", "stopping_criteria", "prefix_allowed_tokens_fn",
    "synced_gpus", "assistant_model", "streamer", "negative_prompt_ids",
    "negative_prompt_attention_mask", "custom_generate", "kwargs", "prompt_ids",
    "return_timestamps", "return_segments", "return_token_timestamps",
    "return_dict_in_generate", "monitor_progress", "force_unique_generate_call",
    "output_attentions", "output_hidden_states", "output_scores", "output_logits",
    "watermarking_config", "cache_config", "compile_config", "assistant_early_exit",
}
TOKENIZER_SKIP = {"text", "text_pair", "text_target", "text_pair_target", "kwargs"}
TOKENIZER_OPTIONS = {"tokenizer_kwargs", "tokenize_kwargs", "tokenizer_encode_kwargs"}
# A value longer than this (as JSON) stays under "More" even if the model sets it.
SHOWN_MAX_LEN = 80


def _model_class(repo, revision):
    for arch in (hub.cached_config(repo, revision) or {}).get("architectures") or []:
        cls = getattr(transformers, arch, None)
        if cls is not None:
            return cls
    return None


def _generation_defaults(repo, revision):
    path = try_to_load_from_cache(repo, "generation_config.json",
                                  revision=hub.resolve_revision(repo, revision))
    if not isinstance(path, str):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fits(kind, value):
    return {"bool": isinstance(value, bool), "int": isinstance(value, int),
            "float": isinstance(value, (int, float)), "str": isinstance(value, str),
            "choice": isinstance(value, str)}.get(kind, True)


def _specs_from_docs(docs, defaults, pre):
    """Specs from {name: doc}; value = preset, else the model default, else the documented
    one. Shown first: presets, and short values the model's config sets except token ids;
    the rest go under "More"."""
    specs = []
    for name, doc in docs.items():
        kind, choices, doc_default = fields.parse_type(doc["type"])
        value = pre[name] if name in pre else defaults.get(name, doc_default)
        if value is not None and not _fits(kind, value):
            kind = "json"
        s = fields.spec(name, kind, value, value, doc["help"], doc["type"], name in pre, choices)
        s["shown"] = name in pre or (name in defaults
                                     and not name.endswith(("_token_id", "_token_ids"))
                                     and len(json.dumps(defaults[name], default=str)) <= SHOWN_MAX_LEN)
        specs.append(s)
    for name, value in pre.items():  # preset keys no docstring lists are still sent
        if name not in docs:
            s = fields.spec(name, fields.kind_of(value), value, value, preset=True)
            s["shown"] = True
            specs.append(s)
    return specs


def dict_schema(option, repo, revision, value):
    """Key fields for a dict option of the chosen model, or None for a key/value table."""
    pre = value if isinstance(value, dict) else {}
    if option == "generate_kwargs":
        docs = {}
        cls = _model_class(repo, revision)
        if cls is not None and getattr(cls, "generate", None) is not None:
            docs.update(fields.parse_args_doc(inspect.getdoc(cls.generate)))
        for name, doc in fields.parse_args_doc(inspect.getdoc(GenerationConfig)).items():
            docs.setdefault(name, doc)
        docs = {n: d for n, d in docs.items() if n not in GENERATE_SKIP}
        return _specs_from_docs(docs, _generation_defaults(repo, revision), pre)
    if option in TOKENIZER_OPTIONS:
        docs = fields.parse_args_doc(inspect.getdoc(transformers.PreTrainedTokenizerBase.__call__))
        docs = {n: d for n, d in docs.items() if n not in TOKENIZER_SKIP}
        return _specs_from_docs(docs, {}, pre) if docs else None
    return None


def load(task, repo, revision, device, dtype, trust_remote_code, memory=None):
    # memory: the diffusers memory options; transformers pipelines don't use them.
    return pipeline(task, model=repo, revision=hub.resolve_revision(repo, revision),
                    device=device, dtype=DTYPES[dtype],
                    trust_remote_code=trust_remote_code)


def _sampling_rate(pipe):
    for part in (getattr(pipe, "feature_extractor", None), getattr(pipe, "processor", None)):
        rate = getattr(part, "sampling_rate", None) or getattr(
            getattr(part, "feature_extractor", None), "sampling_rate", None)
        if rate:
            return int(rate)
    return 16000


def run(pipe, task, inputs, opts):
    """Run a loaded pipeline. inputs: text, image, image2, audio, video, start, end."""
    rate = _sampling_rate(pipe)
    start, end = inputs["start"], inputs["end"]
    duration = None
    args, kwargs = [], {}
    for kw, box in manifest.input_spec("transformers", task):
        v = inputs.get(box)
        if box == "audio" and v:
            v = media.decode_audio(v, rate, start, end)
            duration = len(v) / rate
            if task in ("automatic-speech-recognition", "audio-classification"):
                v = {"raw": v, "sampling_rate": rate}
        if box == "text" and not v:
            v = None
        if kw is None:
            if v is None:
                raise ValueError(f"{task} needs the {box} input")
            args.append(v)
        elif v is not None:
            kwargs[kw] = v
    if task == "keypoint-matching":
        args = [args]  # one pair of images
    if task == "automatic-speech-recognition" and whisper.applies(pipe, opts):
        result = whisper.transcribe(pipe, args[0]["raw"], rate, opts)
    else:
        result = pipe(*args, **kwargs, **opts)

    out = {"raw": result}
    kinds = manifest.output_kinds("transformers", task)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if isinstance(result, dict) and "audio" in result and "sampling_rate" in result:
        out["audio"] = tempfile.mktemp(suffix=".wav", dir=OUT_DIR)
        media.write_wav(out["audio"], result["audio"], result["sampling_rate"])
    if task == "automatic-speech-recognition" and isinstance(result, dict) and result.get("chunks"):
        out["srt"] = tempfile.mktemp(suffix=".srt", dir=OUT_DIR)
        Path(out["srt"]).write_text(media.srt_from_chunks(result["chunks"], start, duration or 0),
                                    encoding="utf-8")
    if "text" in kinds:
        out["text"] = outputs.text(result)
    if "label" in kinds:
        out["label"] = outputs.label(result)
    if "highlight" in kinds:
        out["highlight"] = outputs.highlight(result, inputs.get("text"))
    if "annotated" in kinds:
        out["annotated"] = outputs.annotated(result, inputs.get("image"))
    return out
