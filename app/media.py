"""Decode inputs and convert pipeline results, without an ffmpeg binary."""

import wave

import av
import numpy as np


def decode_audio(path, rate, start=0.0, end=None):
    """Any container's first audio stream -> mono float32 at `rate`, cut to [start, end) seconds."""
    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        if start > 0:
            container.seek(int(start * 1e6))

        chunks = []
        for frame in container.decode(audio=0):
            t = float(frame.pts * frame.time_base) if frame.pts is not None else 0.0
            if t + frame.samples / frame.sample_rate < start:
                continue

            if end is not None and t >= end:
                break

            for r in resampler.resample(frame):
                samples = r.to_ndarray().reshape(-1)
                r_start = float(r.pts * r.time_base) if r.pts is not None else t

                lo = max(0, int(round((start - r_start) * rate)))
                hi = len(samples)
                if end is not None:
                    hi = min(hi, int(round((end - r_start) * rate)))

                if hi > lo:
                    chunks.append(samples[lo:hi])

    if not chunks:
        raise ValueError("No audio samples in the requested range")
    return np.concatenate(chunks)


def decode_frames(path, limit=64):
    """A video file's first frames as RGB PIL images, for diffusers video inputs."""
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_image())
            if len(frames) >= limit:
                break

    if not frames:
        raise ValueError("No video frames in the file")
    return frames


def write_wav(path, audio, rate):
    audio = np.asarray(audio, dtype=np.float32)
    audio = audio.squeeze()
    # (channels, samples) -> (samples, channels)
    if audio.ndim > 1 and audio.shape[0] < audio.shape[1]:
        audio = audio.T

    channels = 1 if audio.ndim == 1 else audio.shape[1]
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")

    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())


def srt_time(seconds):
    ms = round(max(seconds, 0) * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)

    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def srt_from_chunks(chunks, offset, duration):
    """SRT text from ASR chunks [{"timestamp": (start, end), "text"}]; times shifted by offset."""
    cues = []
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        start, end = chunk.get("timestamp") or (None, None)
        if not text or start is None:
            continue

        end = duration if end is None else min(end, duration)
        if end <= start:
            end = min(start + 1.0, duration) if start < duration else start + 0.5

        cues.append(f"{len(cues) + 1}\n"
                    f"{srt_time(start + offset)} --> {srt_time(end + offset)}\n"
                    f"{text}\n\n")

    return "".join(cues)


def to_jsonable(obj, images, path="result", limit=64):
    """JSON-safe copy of a pipeline result. PIL images go to `images` as (image, path)."""
    from PIL import Image

    if isinstance(obj, Image.Image):
        images.append((obj, path))
        return f"<image {obj.width}x{obj.height}, shown in the gallery as {path}>"

    if hasattr(obj, "detach"):  # torch tensor
        obj = obj.detach().float().cpu().numpy()

    if isinstance(obj, np.ndarray):
        if obj.size <= limit:
            return obj.tolist()
        return {"shape": list(obj.shape), "dtype": str(obj.dtype),
                "head": obj.reshape(-1)[:8].tolist()}

    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, images, f"{path}.{k}", limit) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        if len(obj) > limit and all(isinstance(x, (int, float, list)) for x in obj[:8]):
            return {"length": len(obj), "head": to_jsonable(list(obj[:8]), images, path, limit)}
        return [to_jsonable(v, images, f"{path}[{i}]", limit) for i, v in enumerate(obj)]

    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    return repr(obj)
