"""Local checkpoint locations for the paper reproduction scripts.

Set ERGOLLM_LLAMA2_MODEL, ERGOLLM_LLAMA3_MODEL and/or ERGOLLM_OPT_MODEL
to existing local checkpoint directories. Model weights are not distributed.
"""
import json
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_MODELS = {
    "llama2": ("ERGOLLM_LLAMA2_MODEL", "Llama-2-7b-hf"),
    "llama3": ("ERGOLLM_LLAMA3_MODEL", "Meta-Llama-3-8B"),
    "opt": ("ERGOLLM_OPT_MODEL", "opt-6.7b"),
}

def checkpoint_path(label):
    env, folder = _MODELS[label]
    return str(Path(os.environ.get(env, str(_REPO / "models" / folder))).expanduser().resolve())

def checkpoint_shard(label, tensor_key):
    root = Path(checkpoint_path(label))
    index = root / "model.safetensors.index.json"
    if index.is_file():
        shard = json.loads(index.read_text())["weight_map"][tensor_key]
        return str(root / shard)
    return str(root / "model.safetensors")
