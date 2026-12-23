"""Convert pipeline results into the result components: text, label (scores with bars),
highlight (entities over the input text), annotated (boxes or masks over the input image).
Which task shows which kind is in manifest.py. The raw result is always shown as JSON.
"""

import numpy as np

KINDS = ["text", "label", "highlight", "annotated", "images", "audio", "srt"]


def _first(result):
    """Unwrap a batch of one: [[...]] -> [...]."""
    if isinstance(result, list) and len(result) == 1 and isinstance(result[0], list):
        return result[0]

    return result


def label(result):
    """{label: score} for gr.Label from the shapes classification pipelines return."""
    r = _first(result)
    if isinstance(r, dict) and "labels" in r and "scores" in r:  # zero-shot-classification
        return dict(zip(r["labels"], map(float, r["scores"])))

    if isinstance(r, dict):
        r = [r]

    out = {}
    for item in r if isinstance(r, list) else []:
        if not isinstance(item, dict) or "score" not in item:
            continue

        name = item.get("label") or item.get("token_str") or item.get("answer") or "?"
        out[str(name).strip() or "?"] = float(item["score"])

    return out or None


def highlight(result, text):
    """gr.HighlightedText value from token-classification entities with offsets."""
    entities = []
    for e in _first(result) if isinstance(result, list) else []:
        if isinstance(e, dict) and e.get("start") is not None and e.get("end") is not None:
            entities.append({"entity": e.get("entity_group") or e.get("entity") or "?",
                             "start": int(e["start"]), "end": int(e["end"])})

    return {"text": text or "", "entities": entities} if text else None


def annotated(result, image):
    """(image, [(box or mask, label)]) for gr.AnnotatedImage, from detection or segmentation."""
    if image is None:
        return None

    r = _first(result)
    notes = []

    if isinstance(r, dict) and "masks" in r:  # mask-generation
        for i, mask in enumerate(r["masks"]):
            notes.append((np.asarray(mask, dtype=np.float32), f"mask {i}"))

    for item in r if isinstance(r, list) else []:
        if not isinstance(item, dict):
            continue

        score = item.get("score")
        name = f"{item.get('label', '?')}" + (f" {score:.2f}" if isinstance(score, float) else "")

        if "box" in item:
            b = item["box"]
            notes.append(((int(b["xmin"]), int(b["ymin"]), int(b["xmax"]), int(b["ymax"])), name))
        elif "mask" in item and item["mask"] is not None:
            mask = np.asarray(item["mask"], dtype=np.float32)
            notes.append((mask / mask.max() if mask.max() > 0 else mask, name))

    return (image, notes)


def text(result):
    """Main text of a generation, ASR or table-QA result."""
    r = result[0] if isinstance(result, list) and result else result
    if isinstance(r, list) and r:
        r = r[0]

    if not isinstance(r, dict):
        return None

    for key in ("text", "generated_text", "answer"):
        value = r.get(key)
        if isinstance(value, list) and value and isinstance(value[-1], dict):  # chat messages
            value = value[-1].get("content")

        if isinstance(value, str):
            return value

    return None
