"""One adapter per library, imported only when a model needs it.

Each adapter module offers:
  option_specs(task, repo)           option field specs (see fields.py)
  dict_schema(option, repo, value)   key fields of a dict option, or None
  presets(task)                                options sent before any field is touched
  load_id(task, repo)                what is loaded for the task: tasks that share it switch
                                     without loading again
  load(task, repo, device, dtype, trust_remote_code) -> pipeline
  run(pipe, task, inputs, opts) -> {"raw", and result kinds: text, label, highlight,
                                     annotated, images, audio, srt}
"""

import importlib
import sys

MODULES = {"transformers": "backends.hf_transformers", "diffusers": "backends.hf_diffusers"}


def get(library):
    return importlib.import_module(MODULES[library])


def imported_libraries():
    """Which of the two libraries this process has imported so far."""
    return sorted(name for name in MODULES if name in sys.modules)
