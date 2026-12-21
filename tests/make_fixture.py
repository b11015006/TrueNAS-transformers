"""Join LibriSpeech dummy clips into a >30 s speech file, as WAV and as Matroska/Opus.

Run with pyarrow, av and numpy (see smoke.sh). Args: <parquet> <out dir>.
The reference transcript is written next to it as speech.txt.
"""

import io
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

parquet, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
table = pq.read_table(parquet).to_pylist()

rate, clips, texts = 16000, [], []
for row in table:
    with av.open(io.BytesIO(row["audio"]["bytes"])) as c:
        rs = av.AudioResampler(format="flt", layout="mono", rate=rate)
        pcm = np.concatenate([r.to_ndarray().reshape(-1) for f in c.decode(audio=0) for r in rs.resample(f)])
    clips += [pcm, np.zeros(rate // 2, np.float32)]  # 0.5 s pause between clips
    texts.append(row["text"])
    if sum(len(c) for c in clips) > 45 * rate:
        break
audio = np.concatenate(clips)


def write(path, codec, fmt, layout="mono"):
    with av.open(str(path), "w") as c:
        s = c.add_stream(codec, rate=48000 if codec == "libopus" else rate, layout=layout)
        rs = av.AudioResampler(format=s.codec_context.format.name, layout=layout, rate=s.codec_context.sample_rate)
        frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = rate
        for f in rs.resample(frame) + rs.resample(None):
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode(None):
            c.mux(p)


write(out / "speech.wav", "pcm_s16le", "wav")
write(out / "speech.mka", "libopus", "matroska", layout="stereo")
(out / "speech.txt").write_text(" ".join(texts) + "\n")
print(f"{len(audio) / rate:.1f} s, {len(texts)} clips -> {out}")
