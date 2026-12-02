"""What the stages share: where things live, who recalls what, which swaps are made."""
from __future__ import annotations

import json
import os
import subprocess
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Models are read from the cache on the data disk and never fetched while an
# experiment runs (fetch them first: see the README). Set before transformers
# is imported.
os.environ.setdefault("HF_HUB_CACHE", str((DATA / "hf" / "hub").resolve()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# ROCm on this machine: copy to the GPU in stages instead of pinning host pages.
os.environ.setdefault("GPU_PINNED_MIN_XFER_SIZE", "4194304")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import facts as facts_mod  # noqa: E402
from .models import Lm, tag  # noqa: E402
TEMPLATES = Path(__file__).parent / "inputs" / "templates.json"

# The five models of stage 0 (three of them are among the post's twelve:
# Qwen2.5-1.5B, Llama-3.2-3B, Granite-3.1-2B) and one deliberately weak model.
MODELS = [
    "Qwen/Qwen2.5-1.5B",
    "meta-llama/Llama-3.2-3B",
    "ibm-granite/granite-3.1-2b-base",
    "HuggingFaceTB/SmolLM2-1.7B",
    "tiiuae/Falcon3-3B-Base",
]
WEAK = ["Qwen/Qwen2.5-0.5B"]

SHORT = {
    "Qwen/Qwen2.5-1.5B": "qwen1.5",
    "meta-llama/Llama-3.2-3B": "llama3",
    "ibm-granite/granite-3.1-2b-base": "granite2",
    "HuggingFaceTB/SmolLM2-1.7B": "smol1.7",
    "tiiuae/Falcon3-3B-Base": "falcon3",
    "Qwen/Qwen2.5-0.5B": "qwen0.5",
}


# ---- keeping the machine cool ------------------------------------------------

def _sensors() -> list[Path]:
    out = []
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hw / "name").read_text().strip() in ("k10temp", "amdgpu"):
                out.append(hw / "temp1_input")
        except OSError:
            pass
    return out


_SENSORS = _sensors()


def temperature() -> float:
    vals = []
    for s in _SENSORS:
        try:
            vals.append(int(s.read_text()) / 1000)
        except (OSError, ValueError):
            pass
    return max(vals) if vals else 0.0


class Pacer:
    """Holds the chip near a target temperature by resting between pieces of work.

    GPU work alone takes this machine to 98-99 C within seconds, and other
    sessions' jobs are paused by their own governors at 95 C. Called after each
    piece of work, this rests for a share of the time the piece took; the share
    grows while the chip is above the target and shrinks while it is below.
    """

    def __init__(self, target: float | None = None, hard: float = 95.0):
        self.target = float(os.environ.get("PK_TARGET_C", 88.0)) if target is None else target
        self.hard, self.rest, self.last, self.rested = hard, 0.0, time.time(), 0.0

    def __call__(self) -> None:
        now = time.time()
        work, temp = now - self.last, temperature()
        if temp >= self.target:
            self.rest = min(self.rest + 0.15 + 0.05 * (temp - self.target), 8.0)
        else:
            self.rest = max(self.rest - 0.1, 0.0)
        if self.rest > 0:
            time.sleep(min(work * self.rest, 20.0))
        while temperature() >= self.hard:
            time.sleep(1.0)
        self.last = time.time()
        self.rested += self.last - now


pace = Pacer()


# ---- provenance --------------------------------------------------------------

def manifest() -> dict:
    import transformers

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def snapshot(name: str) -> str:
    """The revision of a model's files in the local cache."""
    ref = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + name.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip()


# ---- prompts and keys --------------------------------------------------------

def chosen_templates() -> dict[str, str]:
    return json.loads(TEMPLATES.read_text())


def encode_all(lm: Lm, fact_list, template_of: dict[str, str]):
    out = []
    for f in fact_list:
        prompt, a, b = facts_mod.prompt_and_span(template_of[f.relation], f.subject)
        out.append(lm.encode(prompt, a, b, f.answer))
    return out


def keys_dir(name: str) -> Path:
    return DATA / "keys" / tag(name)


class Store:
    """One model's saved run over every fact."""

    def __init__(self, name: str):
        self.name = name
        d = keys_dir(name)
        self.keys = np.load(d / "keys.npy", mmap_mode="r")       # (facts, layers + 1, width)
        meta = np.load(d / "meta.npz")
        self.top1, self.answer_tok, self.rank = meta["top1"], meta["answer_tok"], meta["rank"]
        self.key_pos = meta["key_pos"]
        self.n_layers = self.keys.shape[1] - 1
        self.width = self.keys.shape[2]

    @property
    def recalled(self) -> np.ndarray:
        """Facts the model answers on its own: the token it says next is the
        first token of the answer."""
        return (self.answer_tok >= 0) & (self.top1 == self.answer_tok)

    def take(self, rows: np.ndarray, layer: int, device: str = "cuda") -> torch.Tensor:
        """Keys of ``rows`` (in the order given) at one layer."""
        order = np.argsort(rows, kind="stable")
        got = np.ascontiguousarray(self.keys[rows[order], layer])
        out = np.empty_like(got)
        out[order] = got
        return to_device(out, device)


COPY_BYTES = 1 << 20


def to_device(array: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """Copy an array to the GPU about a megabyte at a time.

    Long runs here have died of memory faults in different libraries, always
    in a phase that makes large host-to-GPU copies (a model being loaded, the
    training keys of a layer) and never in the phase that makes thousands of
    small ones (D3). Small pieces cost nothing, so every copy is made of them.
    """
    host = torch.from_numpy(array)
    if device == "cpu" or host.shape[0] == 0:
        return host.to(device)
    out = torch.empty(host.shape, dtype=host.dtype, device=device)
    step = max(1, COPY_BYTES // max(1, host[0].numel() * host.element_size()))
    for lo in range(0, host.shape[0], step):
        out[lo: lo + step] = host[lo: lo + step].to(device)
    return out


# ---- which swaps -------------------------------------------------------------

def seed_for(*parts: str) -> int:
    return zlib.crc32("|".join(parts).encode())


def draw_pairs(fact_list, usable: np.ndarray, recipient_answer_tok: np.ndarray, split: str,
               seed: int) -> tuple[np.ndarray, np.ndarray]:
    """For every usable fact s of the split, one usable fact t of the same
    relation and split whose answer differs from s's, in words and in the
    recipient's first token. The swap puts s's key into the prompt about t; it
    counts when the recipient then says s's answer. With no swap it cannot.
    """
    rng = np.random.default_rng(seed)
    by_relation: dict[str, list[int]] = {}
    for f in fact_list:
        if f.split == split and usable[f.index]:
            by_relation.setdefault(f.relation, []).append(f.index)
    donors, hosts = [], []
    for relation in sorted(by_relation):
        members = by_relation[relation]
        for s in members:
            options = [t for t in members
                       if recipient_answer_tok[t] != recipient_answer_tok[s]
                       and fact_list[t].answer.lower() != fact_list[s].answer.lower()]
            if options:
                donors.append(s)
                hosts.append(options[int(rng.integers(len(options)))])
    return np.array(donors, dtype=np.int64), np.array(hosts, dtype=np.int64)


def host_tensors(lm: Lm, encoded, hosts: np.ndarray):
    """The recipient's prompts for the facts ``hosts``: ids, mask, key columns."""
    ids, mask, shift = lm.batch([encoded[t].ids for t in hosts])
    cols = torch.tensor(shift + np.array([encoded[t].key_pos for t in hosts]), device=lm.device)
    return ids, mask, cols


def starts_with_answer(texts: list[str], answers: list[str]) -> np.ndarray:
    """The stricter rule: the generated words begin with the whole answer."""
    return np.array([t.strip().lower().startswith(a.strip().lower()) for t, a in zip(texts, answers)])
