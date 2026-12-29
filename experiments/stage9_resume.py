"""Bounded, restartable construction of stage 9 indexes.

    python -m experiments.stage9_resume check          # eight validation titles, CPU
    python -m experiments.stage9_resume index --blocks 1  # one 4096-title GPU block

The index command requires an explicit block budget. Repeat to continue. The
old unmarked .part.npy is left untouched. No retrieval is scored here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments import stage9 as s9

BATCH = 64
BLOCK = 4096


def check_rows(a, n, width=s9.K):
    if a.shape != (n, width) or a.dtype != np.float16:
        raise ValueError("wrong index shape or dtype")
    if not np.isfinite(a).all() or not a.any(axis=1).all():
        raise ValueError("empty or nonfinite index row")


def extend(target: Path, work: Path, texts, encode, budget, block=BLOCK, batches=None):
    """Publish only completed blocks. Join in input order after the last one."""
    if target.exists():
        raise FileExistsError(target)
    work.mkdir(parents=True, exist_ok=True)
    parts = []
    if batches is None:
        batches = (np.arange(i, min(i + block, len(texts))) for i in range(0, len(texts), block))
    hi = 0
    for idx in batches:
        lo, hi = hi, hi + len(idx)
        path = work / f"{lo}-{hi}.npy"
        parts.append((path, idx))
        if path.exists():
            check_rows(np.load(path, mmap_mode="r"), hi - lo)
            continue
        if budget == 0:
            return False
        rows = encode([texts[i] for i in idx])
        check_rows(rows, hi - lo)
        with TemporaryDirectory(dir=work) as tmp:
            tmpfile = Path(tmp) / "rows.npy"
            with tmpfile.open("wb") as f:
                np.save(f, rows)
                f.flush()
                os.fsync(f.fileno())
            os.link(tmpfile, path)
        budget -= 1
        s9.s0.log("saved rows", lo, "to", hi, "of", len(texts))
    if hi != len(texts) or not np.array_equal(np.sort(np.concatenate([idx for _, idx in parts])), np.arange(hi)):
        raise ValueError("batches do not cover every row exactly once")
    with TemporaryDirectory(dir=target.parent) as tmp:
        tmpfile = Path(tmp) / "index.npy"
        out = np.lib.format.open_memmap(tmpfile, mode="w+", dtype=np.float16, shape=(len(texts), s9.K))
        for path, idx in parts:
            out[idx] = np.load(path)
        out.flush()
        del out
        os.link(tmpfile, target)
    return True


def project(lm, hub, layer, texts, batch=BATCH, prompt="article", kind="last"):
    out = np.zeros((len(texts), s9.K), dtype=np.float16)

    def keep(idx, z):
        out[idx] = hub.into((lm.name, f"{prompt}|{kind}"), z).float().cpu().numpy().astype(np.float16)

    s9.read_key(lm, texts, prompt, kind, layer, keep, max_batch=batch)
    return out


def bare_batches(lm, texts):
    """Group the full list as in D33, preserving every original batch and padding width."""
    rows = s9.s6.token_rows(lm, texts)
    order = sorted(set(range(len(rows))), key=lambda i: len(rows[i]))
    return list(s9.padded_batches(rows, order))


def check_bare(lm, hub, layer, texts, n):
    result = np.zeros((n, s9.K), dtype=np.float16)
    for idx in bare_batches(lm, texts):
        selected = idx < n
        if selected.any():
            z = project(lm, hub, layer, [texts[i] for i in idx], 1024, "bare", "mean")
            result[idx[selected]] = z[selected]
    return result


def verify_array(path, n, width):
    arr = np.load(path, mmap_mode="r")
    if arr.shape != (n, width):
        raise ValueError(f"{path}: unexpected shape {arr.shape}")
    for i in range(0, n, BLOCK):
        check_rows(arr[i:i + BLOCK], min(BLOCK, n - i), width)
    print(path.name, n, "rows verified")


def verify():
    """Check all inputs, then build and check the two embedder arrays."""
    record = json.loads((s9.s6.OUT / "titles.json").read_text())["lists"]["test"]
    fresh = json.loads((s9.OUT / "fresh.json").read_text())
    if (s9.s6.checksum(s9.s6.list_path("test")) != record["sha256"]
            or s9.s6.checksum(s9.fresh_path()) != fresh["sha256"]):
        raise ValueError("input list checksum mismatch")
    lists = {"test": s9.s6.names_of("test"), "fresh": [r["alias"] for r in s9.fresh()]}
    if (len(lists["test"]), len(lists["fresh"])) != (record["names"], fresh["kept"]):
        raise ValueError("unexpected input length")
    for which, texts in lists.items():
        for model in s9.ex.MODELS:
            for prompt, kind in s9.READ:
                verify_array(s9.space_path(which, prompt, kind, model), len(texts), s9.K)
    says = json.loads(s9.says_path(s9.ex.MODELS[0], "fresh").read_text())
    if len(says["alias"]) != len(lists["fresh"]) or len(says["val"]) != 2000:
        raise ValueError("missing written answers")
    s9.embed(lists)
    for which, texts in lists.items():
        verify_array(s9.embedder_path(which), len(texts), 768)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    check_parser = sub.add_parser("check")
    check_parser.add_argument("--gpu", action="store_true")
    index_parser = sub.add_parser("index")
    index_parser.add_argument("--blocks", type=int, required=True)
    index_parser.add_argument("--list", dest="which", choices=["test", "fresh"], default="test")
    models = {s9.ex.SHORT[m]: m for m in s9.ex.MODELS[2:]}
    for command in [check_parser, index_parser]:
        command.add_argument("--model", choices=models, default="granite2")
        command.add_argument("--key", choices=["article", "bare"], default="article")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cmd == "verify":
        verify()
        return
    check = args.cmd == "check"
    model = models[args.model]
    prompt, kind = next(pair for pair in s9.READ if pair[0] == args.key)
    batch = BATCH if prompt == "article" else 1024
    layer = s9.chosen_layers()[f"{prompt}|{kind}"][model]
    hub_path = s9.hub_path(prompt, kind)
    if not check:
        if args.blocks < 1:
            parser.error("--blocks must be positive")
        target = s9.space_path(args.which, prompt, kind, model)
        if target.exists():
            print("Index already exists, leaving it unchanged.")
            return
        if args.which == "test":
            digest = s9.s6.checksum(s9.s6.list_path("test"))
            record = json.loads((s9.s6.OUT / "titles.json").read_text())["lists"]["test"]
            texts = s9.s6.names_of("test")
            count = record["names"]
        else:
            digest = s9.s6.checksum(s9.fresh_path())
            record = json.loads((s9.OUT / "fresh.json").read_text())
            texts = [r["alias"] for r in s9.fresh()]
            count = record["kept"]
        if digest != record["sha256"] or len(texts) != count:
            raise ValueError("names differ from the registered list")
        config = [digest, s9.s6.checksum(hub_path), s9.ex.snapshot(model), layer,
                  s9.PROMPTS[prompt], batch, BLOCK, torch.__version__]
        run = hashlib.sha256(json.dumps(config).encode()).hexdigest()
        work = s9.WORK / "resume" / run
    device = "cpu" if check and not args.gpu else "cuda"
    hub = s9.hub_mod.load(hub_path, device=device)
    lm = s9.ex.Lm(model, device=device)
    lm.after_batch = s9.ex.Pacer(target=82)
    try:
        if check:
            block = 512 if args.gpu else 4
            texts = s9.s6.names_of("val")[:2 * block]
            saved = np.load(s9.space_path("val", prompt, kind, model), mmap_mode="r")[:len(texts)]
            if prompt == "bare" and args.gpu:
                a = check_bare(lm, hub, layer, s9.s6.names_of("val"), len(texts)).astype(float)
                b = saved.astype(float)
            else:
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / "check.npy"
                    work = Path(tmp) / "blocks"
                    def encode(rows):
                        return project(lm, hub, layer, rows, batch if args.gpu else 3, prompt, kind)
                    if extend(path, work, texts, encode, 1, block=block):
                        raise RuntimeError("premature completion")
                    if not extend(path, work, texts, encode, 1, block=block):
                        raise RuntimeError("failed to resume")
                    a, b = np.load(path).astype(float), saved.astype(float)
            cos = (a*b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            print(model, prompt, len(cos), "validation rows, min/median cosine", cos.min(), np.median(cos))
            if not (cos > 0.99).all():
                raise ValueError("validation mismatch")
        else:
            batches = bare_batches(lm, texts) if prompt == "bare" else None
            budget = args.blocks * (4 if batches is not None else 1)
            done = extend(target, work, texts, lambda rows: project(lm, hub, layer, rows, batch, prompt, kind),
                          budget, batches=batches)
            print(f"{target.name} complete" if done else "Paused after requested blocks")
    finally:
        lm.close()


if __name__ == "__main__":
    main()
