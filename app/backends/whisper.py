"""Whisper long-form transcription with segment timestamps, as breeze-asr-caption's
transcribe.py does it.

The ASR pipeline reaches the same generate() call but decodes the result
differently, and its words and timestamps drift from the direct call. For Whisper
with segment timestamps the app uses this path instead, reusing the pipeline's
loaded model, feature extractor and tokenizer.
"""

import torch

# Pipeline-level options; everything else is a generate() argument.
PIPELINE_ONLY = {"return_timestamps", "return_language", "chunk_length_s", "stride_length_s",
                 "ignore_warning", "decoder_kwargs", "generate_kwargs"}


def applies(pipe, opts):
    return (getattr(pipe, "type", None) == "seq2seq_whisper"
            and opts.get("return_timestamps") is True
            and not opts.get("chunk_length_s"))


def transcribe(pipe, audio, rate, opts):
    fe, model = pipe.feature_extractor, pipe.model
    gen = dict(opts.get("generate_kwargs") or {})
    gen.update({k: v for k, v in opts.items() if k not in PIPELINE_ONLY})

    if gen.get("language") in ("auto", "", None):
        gen.pop("language", None)

    # Over 30 s keeps the full length (truncation=False) so generate() decodes sequentially.
    feat = fe(audio, sampling_rate=rate, return_tensors="pt", truncation=False,
              padding="longest", return_attention_mask=True)
    if feat.input_features.shape[-1] < fe.nb_max_frames:  # under 30 s: normal padded path
        feat = fe(audio, sampling_rate=rate, return_tensors="pt", return_attention_mask=True)

    with torch.no_grad():
        out = model.generate(
            feat.input_features.to(model.device, model.dtype),
            attention_mask=feat.attention_mask.to(model.device),
            return_timestamps=True, return_segments=True, **gen)

    chunks = []
    for seg in out["segments"][0]:
        text = pipe.tokenizer.decode(seg["tokens"], skip_special_tokens=True).strip()
        if text:
            chunks.append({"timestamp": (round(float(seg["start"]), 3),
                                         round(float(seg["end"]), 3)),
                           "text": text})

    return {"text": " ".join(c["text"] for c in chunks), "chunks": chunks,
            "decoder": "whisper long-form generate (segments)"}
