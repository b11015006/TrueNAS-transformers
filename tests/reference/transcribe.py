# Reference for the SRT parity check in smoke.sh: transcribe.py from the
# breeze-asr-caption skill, with the device changed to CPU and float32 so it runs
# where the test runs. Run it with --model openai/whisper-tiny --language en.
"""Caption an audio/video file to SRT with MediaTek-Research/Breeze-ASR-25 (local HF cache).

Run in the conda `whisper` env:
  conda run --no-capture-output -n whisper python transcribe.py <media> <out.srt> [--start S] [--end S] [--language zh]

SRT timestamps are absolute positions in the original media, even when --start is used.
"""
import argparse

from runtime import prepare_transformers

prepare_transformers()

import av
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ap = argparse.ArgumentParser()
ap.add_argument("media")
ap.add_argument("out")
ap.add_argument("--start", type=float, default=0.0, help="seconds")
ap.add_argument("--end", type=float, default=None, help="seconds; default end of file")
ap.add_argument("--language", default="zh", help="Whisper language code, e.g. zh, en; 'auto' to detect")
ap.add_argument("--model", default="MediaTek-Research/Breeze-ASR-25")
a = ap.parse_args()
if a.start < 0 or (a.end is not None and a.end <= a.start):
    ap.error("--start must be >= 0 and --end must be greater than --start")

# Decode with PyAV (no ffmpeg binary needed): any container -> 16 kHz mono float32.
c = av.open(a.media)
rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
if a.start > 0:
    c.seek(int(a.start * 1e6))
chunks = []
for f in c.decode(audio=0):
    t = float(f.pts * f.time_base)
    if t + f.samples / f.sample_rate < a.start:
        continue
    if a.end is not None and t >= a.end:
        break
    for r in rs.resample(f):
        samples = r.to_ndarray().reshape(-1)
        r_start = float(r.pts * r.time_base) if r.pts is not None else t
        lo = max(0, int(round((a.start - r_start) * 16000)))
        hi = len(samples)
        if a.end is not None:
            hi = min(hi, int(round((a.end - r_start) * 16000)))
        if hi > lo:
            chunks.append(samples[lo:hi])
if not chunks:
    raise RuntimeError("No audio samples found in the requested time range")
audio = np.concatenate(chunks)
print("audio seconds", len(audio) / 16000, flush=True)

proc = WhisperProcessor.from_pretrained(a.model, local_files_only=True)
model = WhisperForConditionalGeneration.from_pretrained(
    a.model, torch_dtype=torch.float32, local_files_only=True
).to("cpu").eval()

# >30 s must keep full length (truncation=False) so generate() does sequential long-form decoding.
feat = proc(audio, sampling_rate=16000, return_tensors="pt", truncation=False,
            padding="longest", return_attention_mask=True)
if feat.input_features.shape[-1] < 3000:  # <30 s: processor needs the normal padded path
    feat = proc(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)

kw = {} if a.language == "auto" else {"language": a.language}
with torch.no_grad():
    o = model.generate(
        feat.input_features.to("cpu", torch.float32),
        attention_mask=feat.attention_mask.to("cpu"),
        task="transcribe", return_timestamps=True, return_segments=True,
        condition_on_prev_tokens=False, temperature=0.0, no_speech_threshold=0.6,
        logprob_threshold=-1.0, compression_ratio_threshold=2.4, **kw)


def ts(x):
    milliseconds = round((max(x, 0) + a.start) * 1000)
    h, remainder = divmod(milliseconds, 3_600_000)
    m, remainder = divmod(remainder, 60_000)
    s, ms = divmod(remainder, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


n = 0
with open(a.out, "w", encoding="utf-8") as fh:
    for seg in o["segments"][0]:
        txt = proc.decode(seg["tokens"], skip_special_tokens=True).strip()
        if not txt:
            continue
        n += 1
        fh.write(f"{n}\n{ts(float(seg['start']))} --> {ts(float(seg['end']))}\n{txt}\n\n")
print("segments", n)
