"""Drive the app's API with gradio_client and check each result. Args: <url> <fixture dir>."""

import json
import re
import sys
import tempfile
from pathlib import Path

from gradio_client import Client, handle_file
from PIL import Image

url, media = sys.argv[1], Path(sys.argv[2])
# This runs in the app's container: keep the client's downloads out of Gradio's temp folder,
# which the app lists as past results.
client = Client(url, verbose=False, download_files=tempfile.mkdtemp())
failures = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        failures.append(name)


def run(task, repo, text=None, image=None, audio=None, start=0, end=0, options="{}", image2=None):
    """Returns (status, raw JSON, images, audio, srt, text, label, highlight, annotated).
    Run loads the model itself."""
    status, _task, *rest = client.predict(task, repo, "", "cpu", "default", text, image, image2, audio,
                                          None, start, end, options, api_name="/run")
    return [status, *rest]


# Nothing imports transformers or diffusers until a task or model needs it.
check("no library imported at startup", client.predict(api_name="/libraries") == [],
      client.predict(api_name="/libraries"))

# Task list and options come from the installed transformers.
info = client.predict("automatic-speech-recognition", "", "", api_name="/task_info")
names = [f["name"] for f in info[1]]
check("task_info ASR option fields", {"chunk_length_s", "return_timestamps", "generate_kwargs"} <= set(names),
      names)
check("task_info starts from the presets", set(json.loads(info[0])) == {"return_timestamps", "generate_kwargs"},
      info[0][:60])
info = client.predict("zero-shot-classification", "", "", api_name="/task_info")
check("task_info docstring option", "candidate_labels" in [f["name"] for f in info[1]])

# Output converters, on result shapes of tasks without a cached test model.
sys.path.insert(0, "/opt/app")
import fields  # noqa: E402
import manifest  # noqa: E402
import outputs  # noqa: E402
from backends import hf_transformers as hf  # noqa: E402
ents = [{"entity_group": "PER", "start": 0, "end": 5, "word": "Alice", "score": 0.99}]
check("highlight converter", outputs.highlight(ents, "Alice met Bob")["entities"][0]["entity"] == "PER")
pic = Image.new("RGB", (64, 64))
boxes = [{"label": "cat", "score": 0.9, "box": {"xmin": 1, "ymin": 2, "xmax": 30, "ymax": 40}}]
check("box converter", outputs.annotated(boxes, pic)[1][0] == ((1, 2, 30, 40), "cat 0.90"))
segs = [{"label": "sky", "score": None, "mask": Image.new("L", (64, 64), 255)}]
check("mask converter", outputs.annotated(segs, pic)[1][0][0].max() == 1.0)
zs = {"sequence": "x", "labels": ["a", "b"], "scores": [0.7, 0.3]}
check("zero-shot label converter", outputs.label(zs) == {"a": 0.7, "b": 0.3})
gen = [{"generated_text": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}]
check("chat text converter", outputs.text(gen) == "yo")
check("embeddings show only raw JSON", manifest.output_kinds("transformers", "feature-extraction") == set())

# Dict options become their own blocks, with keys from the chosen model.
import app as webapp  # noqa: E402
asr_preset = hf.PRESETS["automatic-speech-recognition"]["generate_kwargs"]
gen = hf.dict_schema("generate_kwargs", "openai/whisper-tiny", None, asr_preset)
names = {s["name"] for s in gen}
check("generate_kwargs keys from Whisper.generate", {"language", "no_speech_threshold"} <= names)
check("generate_kwargs keys from GenerationConfig", {"max_new_tokens", "num_beams"} <= names)
shown = {s["name"] for s in gen if s["shown"]}
check("presets and model defaults shown first", set(asr_preset) <= shown and "max_length" in shown,
      sorted(shown))
by = {s["name"]: s for s in gen}
check("default from generation_config.json", by["max_length"]["value"] == 448, by["max_length"]["value"])
raw = [fields.display(s) for s in gen]
check("untouched block sends only presets", fields.collect_specs(gen, raw) == asr_preset)
raw[[s["name"] for s in gen].index("max_length")] = "200"
check("changed key sent", fields.collect_specs(gen, raw).get("max_length") == 200)
check("bare word in JSON field is text", fields.parse_value({"kind": "json", "name": "x"}, "zh") == "zh")
tok = hf.dict_schema("tokenizer_kwargs", "x", None, None)
check("tokenizer keys from the tokenizer docs", {"padding", "truncation"} <= {s["name"] for s in tok})
check("unknown dict option is a table", hf.dict_schema("forward_params", "x", None, None) is None)
table_group = ("forward_params", {"preset": False}, [None])
check("key/value table collected", webapp.collect_groups([table_group], [[["do_sample", "true"], ["", ""]]])
      == {"forward_params": {"do_sample": True}})

# Field values -> options: untouched defaults are not sent, changes are, empty is unset.
spec = {f["name"]: f for f in hf.option_specs("text-classification")}
check("int field with default", spec["top_k"]["kind"] == "int" and spec["top_k"]["value"] == 1, spec["top_k"])
def collect(task, raw):
    return fields.collect_specs(hf.option_specs(task), raw)


check("untouched default not sent", collect("text-classification", ["1", "default"]) == {})
check("changed value sent", collect("text-classification", ["3", ""]) == {"top_k": 3})
try:
    collect("zero-shot-classification", ["[oops", "", False])
    check("bad JSON rejected", False)
except ValueError as e:
    check("bad JSON rejected", "candidate_labels" in str(e), str(e))

def task_value(update):
    """/repo_info returns the Task update; with interactive set it arrives as a dict."""
    return update.get("value") if isinstance(update, dict) else update


def locked(update):
    return isinstance(update, dict) and update.get("interactive") is False


# A cached repo: tasks from its config.json, best match first.
task, note = client.predict("openai/whisper-tiny", "", None, api_name="/repo_info")
check("cached repo task", task_value(task) == "automatic-speech-recognition" and "Cached" in note, note)
check("task greyed out once a model is chosen", locked(task), task)
task, note = client.predict("openai/whisper-tiny", "", "feature-extraction", api_name="/repo_info")
check("fitting task is kept", task_value(task) == "feature-extraction" and "changed" not in note, task)
task, note = client.predict("openai/whisper-tiny", "", "text-classification", api_name="/repo_info")
check("unfitting task is overridden",
      task_value(task) == "automatic-speech-recognition" and "changed from" in note,
      note[:90])

# A repo that isn't cached: Hub metadata only, no weights. Needs internet.
task, note = client.predict("openai/clip-vit-base-patch32", "", None, api_name="/repo_info")
if "lookup failed" in note:
    print("skip Hub lookup (no internet):", note)
else:
    check("Hub lookup task", task_value(task) == "zero-shot-image-classification", note)
    check("Hub lookup says not cached", "Not cached" in note, "")
    task, note = client.predict("facebook/VGGT-1B", "", "feature-extraction", api_name="/repo_info")
    check("unsupported repo is flagged", "Not a transformers or diffusers model" in note, note[:100])
    task, note = client.predict("stabilityai/stable-diffusion-xl-base-1.0", "", None, api_name="/repo_info")
    check("Hub lookup of a diffusers repo", task_value(task) == "text-to-image" and "diffusers" in note,
          note[:110])
try:
    run(None, "openai/clip-vit-base-patch32", text="x")
    check("run refuses an uncached repo", False, "it ran")
except Exception as e:
    check("run refuses an uncached repo", "no model_index.json or config.json" in str(e), str(e)[:80])

# Text classification.
SST2 = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
status, *out = run("text-classification", SST2, text="I really enjoyed this, it was wonderful.")
check("run loads the model", "Loaded" in status and "text-classification" in status, status)
check("text-classification", out[0][0]["label"] == "POSITIVE", out[0])
check("label output", isinstance(out[5], dict) and out[5].get("label") == "POSITIVE", out[5])
status, *out = run("image-classification", SST2, text="Dreadful and boring.")
check("run overrides an unfitting task", "text-classification" in status, status)
check("second run reuses the model", out[0][0]["label"] == "NEGATIVE", out[0])

# Image classification from a generated picture.
img = media / "red.png"
Image.new("RGB", (224, 224), (220, 30, 30)).save(img)
_, *out = run("image-classification", "microsoft/resnet-18", image=handle_file(str(img)), options='{"top_k": 3}')
check("image-classification", len(out[0]) == 3 and "label" in out[0][0], out[0][:1])
check("image label output", isinstance(out[5], dict) and len(out[5].get("confidences", [])) == 3,
      str(out[5])[:80])

# Long-form ASR with segment timestamps and SRT, from Matroska/Opus (no ffmpeg).
ASR = ("automatic-speech-recognition", "openai/whisper-tiny")
asr_opts = json.dumps({"return_timestamps": True,
                       "generate_kwargs": {"language": "en", "task": "transcribe",
                                           "condition_on_prev_tokens": False, "temperature": 0.0,
                                           "no_speech_threshold": 0.6, "logprob_threshold": -1.0,
                                           "compression_ratio_threshold": 2.4}})
status, *out = run(*ASR, audio=handle_file(str(media / "speech.mka")), options=asr_opts)
check("run switches to whisper", "whisper-tiny" in status, status)
result, srt_path = out[0], out[3]
chunks = result.get("chunks", [])
words = set(re.findall(r"[a-z']+", (media / "speech.txt").read_text().lower()))
got = set(re.findall(r"[a-z']+", result["text"].lower()))
overlap = len(words & got) / max(len(words), 1)
check("ASR long-form text", overlap > 0.6, f"word overlap {overlap:.2f}, {len(chunks)} chunks")
check("ASR text output", isinstance(out[4], str) and "Quilter" in out[4], str(out[4])[:60])
check("ASR uses Whisper long-form generate", "long-form" in result.get("decoder", ""), result.get("decoder"))
last_end = chunks[-1]["timestamp"][1] if chunks else 0
check("ASR timestamps past 30 s", bool(chunks) and (last_end or 0) > 30, f"last end {last_end}")
srt = Path(srt_path).read_text(encoding="utf-8") if srt_path else ""
check("SRT written", srt.startswith("1\n00:00:"), srt[:60].replace("\n", " | "))

# Byte-identical SRT to breeze-asr-caption's transcribe.py (smoke.sh made ref.srt).
ref = media / "ref.srt"
if ref.exists():
    _, *out = run(*ASR, audio=handle_file(str(media / "speech.wav")), options=asr_opts)
    app_srt = Path(out[3]).read_bytes() if out[3] else b""
    check("SRT matches transcribe.py byte for byte", app_srt == ref.read_bytes(),
          f"{len(app_srt)} vs {ref.stat().st_size} bytes")
else:
    check("reference SRT made", False, "smoke.sh did not write ref.srt")

# A time range keeps SRT times absolute.
_, *out = run(*ASR, audio=handle_file(str(media / "speech.wav")), start=20, end=40, options=asr_opts)
srt = Path(out[3]).read_text(encoding="utf-8") if out[3] else ""
first = re.search(r"(\d\d):(\d\d):(\d\d),\d{3} -->", srt)
first_s = int(first.group(2)) * 60 + int(first.group(3)) if first else -1
check("SRT offset for range", 19 <= first_s <= 25, f"first cue at {first_s}s")

task, note = client.predict("", "", "text-classification", api_name="/repo_info")
check("clearing the model unlocks the task", isinstance(task, dict) and task.get("interactive") is True, task)
check("transformers runs never import diffusers", client.predict(api_name="/libraries") == ["transformers"],
      client.predict(api_name="/libraries"))
# diffusers: a cached pipeline repo (model_index.json, no root config.json).
SD = "hf-internal-testing/tiny-sd-pipe"
task, note = client.predict(SD, "", None, api_name="/repo_info")
check("cached diffusers repo", task_value(task) == "text-to-image" and "Cached, diffusers" in note
      and "inpainting" in note, note[:110])
info = client.predict("text-to-image", SD, "", api_name="/task_info")
names = [f["name"] for f in info[1]]
check("diffusers options from __call__", {"seed", "num_inference_steps", "guidance_scale", "negative_prompt"}
      <= set(names) and not any("embeds" in n or n in ("latents", "prompt") for n in names), names)
# The form's input boxes come from the model's own class: SD text-to-image takes a
# prompt only. task_info returns updates for text, image, image2, audio, video.
text_u, image_u, mask_u = info[2], info[3], info[4]
check("SD text-to-image shows only the prompt", text_u.get("visible") and text_u.get("label") == "Prompt"
      and not image_u.get("visible") and not mask_u.get("visible"), [text_u, image_u, mask_u])
info = client.predict("inpainting", SD, "", api_name="/task_info")
check("inpainting shows image and mask", info[3].get("visible") and info[4].get("visible")
      and info[4].get("label", "").startswith("Mask"), info[4])
# A prompt with commas through the generated fields (JSON-kind field, plain text).
from backends import hf_diffusers  # noqa: E402
sd_specs = hf_diffusers.option_specs("text-to-image", SD)
raw = [fields.display(s) for s in sd_specs]
raw[[s["name"] for s in sd_specs].index("negative_prompt")] = "blurry, low quality"
check("comma prompt in a field is text", fields.collect_specs(sd_specs, raw).get("negative_prompt")
      == "blurry, low quality")
opts = json.dumps({"num_inference_steps": 2, "seed": 7, "negative_prompt": "blurry, low quality"})


def image_bytes(gallery):
    """First image of a gallery output; it arrives as an update dict with "value"."""
    items = gallery.get("value") if isinstance(gallery, dict) else gallery
    item = items[0]
    path = item["image"] if isinstance(item, dict) else item[0]
    path = path["path"] if isinstance(path, dict) else path
    return Image.open(path).convert("RGB").tobytes()


status, *out = run("text-to-image", SD, text="a red square", options=opts)
check("diffusers text-to-image", "diffusers" in status and out[0].get("seed") == 7 and out[1], status)
first = image_bytes(out[1])
_, *out = run("text-to-image", SD, text="a red square", options=opts)
check("same seed, same image", image_bytes(out[1]) == first)
_, *out = run("text-to-image", SD, text="a red square", options=json.dumps({"num_inference_steps": 2}))
past, others = client.predict(api_name="/history")
captions = [p["caption"] for p in past]
check("past results: newest first, by hash id", image_bytes(past) == image_bytes(out[1])
      and image_bytes(past[1:]) == first and len(set(captions)) == len(captions)
      and re.fullmatch(r"[0-9a-f]{12}/image\.webp", captions[0]), captions)
check("past results list the SRT and audio files", any(".srt" in str(f) for f in others["value"])
      and any(".wav" in str(f) for f in others["value"]), others)
check("no seed: a random one is reported", isinstance(out[0].get("seed"), int), out[0])
status, *out = run("image-to-image", SD, text="a red square", image=handle_file(str(img)), options=opts)
check("diffusers image-to-image", "image-to-image" in status
      and out[0].get("pipeline") == "StableDiffusionImg2ImgPipeline", out[0])
mask = media / "mask.png"
Image.new("L", (224, 224), 255).save(mask)
status, *out = run("inpainting", SD, text="a red square", image=handle_file(str(img)),
                   image2=handle_file(str(mask)), options=opts)
check("diffusers inpainting", out[0].get("pipeline") == "StableDiffusionInpaintPipeline" and out[1], out[0])
check("past results include uploads", any(p["caption"].endswith("/mask.png")
                                          for p in client.predict(api_name="/history")[0]))
check("diffusers imported once needed", client.predict(api_name="/libraries") == ["diffusers", "transformers"],
      client.predict(api_name="/libraries"))
print(client.predict(api_name="/unload"))
sys.exit(1 if failures else 0)
