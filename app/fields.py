"""Option fields shared by every backend: docstring parsing, field values, what to send.

A field spec is a dict: name, kind (int|float|bool|str|choice|json), choices, default,
value (what the field starts with), help, type (docstring text) and preset (always sent).
Nothing here imports transformers or diffusers.
"""

import ast
import json
import re

ARG_LINE = re.compile(r"(\w+) \((.*)\)\s*:?\s*$")


def parse_args_doc(doc):
    """{name: {"type", "help"}} from a Google-style "Args:" section."""
    lines = (doc or "").splitlines()
    start = next((i for i, line in enumerate(lines)
                  if line.strip() in ("Args:", "Arguments:", "Parameters:")), None)
    if start is None:
        return {}

    out, indent, current = {}, None, None

    for line in lines[start + 1:]:
        if not line.strip():
            continue

        depth = len(line) - len(line.lstrip())
        if indent is None:
            indent = depth

        if depth < indent:
            break

        match = ARG_LINE.match(line.strip()) if depth == indent else None
        if match:
            current = match.group(1)
            out[current] = {"type": match.group(2).replace("`", ""), "help": ""}
        elif current:
            out[current]["help"] = (out[current]["help"] + " " + line.strip()).strip()

    return out


def parse_type(text):
    """(kind, choices, default) from a docstring type such as 'int, *optional*, defaults
    to 5' or 'str, *optional*, defaults to "none"'."""
    bare = re.sub(r"\*?optional\*?", "", text)
    base = re.split(r"defaults to", bare, maxsplit=1)[0].strip(" ,")

    default = None
    m = re.search(r"defaults to\s+(.+?)\s*$", text)
    if m:
        try:
            default = ast.literal_eval(m.group(1).strip().rstrip("."))
        except (ValueError, SyntaxError):
            default = None  # prose such as "the model's generation config"

    choices = re.findall(r'"([^"]+)"', base)
    low = base.lower()

    if len(choices) >= 2:
        kind = "choice"
    elif " or " in low:
        kind = "json"  # e.g. "str or bool", "str or list[str]"
    elif low.startswith("bool"):
        kind = "bool"
    elif low.startswith("int"):
        kind = "int"
    elif low.startswith("float"):
        kind = "float"
    elif low.startswith("str") and "list" not in low and "dict" not in low:
        kind = "str"
    else:
        kind = kind_of(default)

    return kind, choices, default


def kind_of(value):
    """Field kind for a Python value of unknown declared type."""
    if isinstance(value, bool):
        return "bool"

    if isinstance(value, int):
        return "int"

    if isinstance(value, float):
        return "float"

    return "json"


def spec(name, kind, default, value=None, help_text="", type_text="", preset=False, choices=()):
    """A field spec; value defaults to the default."""
    value = default if value is None and not preset else value
    if isinstance(value, (dict, list)):
        kind = "json"

    return {"name": name, "kind": kind, "choices": list(choices), "default": default,
            "value": value, "help": help_text, "type": type_text, "preset": preset}


def parse_value(f, v):
    """A field's raw value as the option value; None for an empty field.
    JSON fields take JSON, or any text that doesn't start like JSON ([, {, ") as a
    string: "zh", or a prompt such as "blurry, low quality"."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return None

    kind = f["kind"]

    if kind == "int":
        return int(str(v).strip())

    if kind == "float":
        return float(str(v).strip())

    if kind == "json":
        text = str(v).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            if text[0] in "[{\"":
                raise ValueError(f"{f['name']}: not valid JSON") from None
            return text

    if kind == "bool" and isinstance(v, str):
        return v.strip().lower() == "true"

    return v


def collect_specs(specs, raw):
    """Values to send from fields: presets, and anything that differs from its default."""
    out = {}
    for f, v in zip(specs, raw):
        v = parse_value(f, v)
        if v is not None and (f["preset"] or v != f["default"]):
            out[f["name"]] = v

    return out


def display(f):
    """A field's starting text: JSON, except plain strings in JSON fields stay bare."""
    v = f["value"]
    if v is None:
        return ""

    if f["kind"] == "json":
        if isinstance(v, str):
            return v
        return json.dumps(v, ensure_ascii=False, indent=2 if isinstance(v, dict) else None)

    return str(v)


def is_dict_option(f):
    """Options edited as their own block: JSON-typed and dict-shaped."""
    if f["kind"] != "json":
        return False

    name, typ = f["name"], f["type"].lower()
    return (isinstance(f["value"], dict) or "dict" in typ or name.endswith("_kwargs")
            or name.endswith("_params") or name == "parameters")
