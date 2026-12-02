"""Running a language model: prompts in; keys, answers and swaps out.

A KEY is the model's hidden state at the last token of the subject, at one
layer. Layers are counted as the model's ``hidden_states`` are: 0 is the output
of the embedding, l >= 1 the output of block l - 1; the last (l = n_layers) is
recorded but never swapped, since only the same token's own prediction reads it.

A SWAP replaces one such state in a running model and lets the layers above
carry on. Every prompt begins with one non-content token (the tokenizer's own
start token, or the end-of-text token where it adds none), so that a subject is
never the first thing a model sees.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def tag(name: str) -> str:
    return name.replace("/", "__")


@dataclass
class Encoded:
    ids: list[int]       # the prompt's tokens, lead token included
    key_pos: int         # index of the subject's last token
    answer_tok: int      # first token of the answer after this prompt, -1 if unusable


class Lm:
    def __init__(self, name: str, device: str = "cuda", dtype=torch.bfloat16):
        self.name = name
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.width = self.model.config.hidden_size
        bos, eos = self.tok.bos_token_id, self.tok.eos_token_id
        probe = self.tok("a", add_special_tokens=True)["input_ids"]
        self.adds_lead = bos is not None and probe[0] == bos
        self.lead = bos if bos is not None else eos
        if self.lead is None:
            raise ValueError(f"{name}: no start or end token to lead a prompt with")
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.lead
        self.after_batch = None      # called after every batch run on the GPU (pacing)

    def _done(self) -> None:
        if self.after_batch is not None:
            self.after_batch()

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()

    # ---- tokens -------------------------------------------------------------

    def _ids(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tok(text, add_special_tokens=self.adds_lead, return_offsets_mapping=True)
        ids, spans = list(enc["input_ids"]), [tuple(s) for s in enc["offset_mapping"]]
        if not self.adds_lead:
            ids, spans = [self.lead] + ids, [(0, 0)] + spans
        return ids, spans

    def encode(self, prompt: str, start: int, stop: int, answer: str) -> Encoded:
        """Tokens of a prompt whose subject is prompt[start:stop]."""
        ids, spans = self._ids(prompt)
        inside = [i for i, (a, b) in enumerate(spans) if b > a and a < stop and b > start]
        key_pos = inside[-1] if inside else -1
        full, _ = self._ids(prompt + " " + answer)
        ok = key_pos >= 1 and len(full) > len(ids) and full[: len(ids)] == ids
        return Encoded(ids, key_pos, full[len(ids)] if ok else -1)

    def batch(self, id_lists: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Left-padded ids and mask, and each row's shift from its padding."""
        width = max(len(x) for x in id_lists)
        ids = torch.full((len(id_lists), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(id_lists), width), dtype=torch.long)
        shift = np.zeros(len(id_lists), dtype=np.int64)
        for i, x in enumerate(id_lists):
            ids[i, width - len(x):] = torch.tensor(x)
            mask[i, width - len(x):] = 1
            shift[i] = width - len(x)
        return ids.to(self.device), mask.to(self.device), shift

    # ---- a plain run --------------------------------------------------------

    @torch.no_grad()
    def keys_and_answers(self, encoded: list[Encoded], batch_size: int = 128, keys: bool = True):
        """For every prompt: its key at every layer, the token the model says
        next, and how many tokens it puts above the answer's first token.

        Returns (keys (n, n_layers + 1, width) float32 or None, top1 (n,), rank (n,)).
        """
        n = len(encoded)
        out_keys = np.zeros((n, self.n_layers + 1, self.width), dtype=np.float32) if keys else None
        top1 = np.zeros(n, dtype=np.int64)
        rank = np.full(n, -1, dtype=np.int64)
        order = np.argsort([len(e.ids) for e in encoded], kind="stable")
        for lo in range(0, n, batch_size):
            idx = order[lo: lo + batch_size]
            ids, mask, shift = self.batch([encoded[i].ids for i in idx])
            res = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=keys)
            logits = res.logits[:, -1].float()
            top1[idx] = logits.argmax(-1).cpu().numpy()
            ans = torch.tensor([max(encoded[i].answer_tok, 0) for i in idx], device=self.device)
            above = (logits > logits.gather(1, ans[:, None])).sum(-1).cpu().numpy()
            rank[idx] = np.where([encoded[i].answer_tok >= 0 for i in idx], above, -1)
            if keys:
                rows = torch.arange(len(idx), device=self.device)
                cols = torch.tensor(shift + [encoded[i].key_pos for i in idx], device=self.device)
                stack = torch.stack([h[rows, cols] for h in res.hidden_states], dim=1)
                out_keys[idx] = stack.float().cpu().numpy()
            self._done()
        return out_keys, top1, rank

    # ---- the swap -----------------------------------------------------------

    def _hook(self, layer: int, rows: torch.Tensor, cols: torch.Tensor, vectors: torch.Tensor):
        """Replace hidden state [rows, cols] at ``layer`` while the hook lives."""
        if not 0 <= layer < self.n_layers:
            raise ValueError(f"swap layer {layer} outside 0..{self.n_layers - 1}")
        module = self.model.get_input_embeddings() if layer == 0 else self.layers[layer - 1]

        def replace(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden[rows, cols] = vectors.to(hidden.dtype)
            return output

        return module.register_forward_hook(replace)

    @torch.no_grad()
    def swapped(self, ids: torch.Tensor, mask: torch.Tensor, cols: torch.Tensor, layer: int,
                vectors: torch.Tensor, new_tokens: int = 1, batch_size: int = 1024) -> np.ndarray:
        """The tokens the model says next when row i's state at (layer, cols[i])
        is replaced by vectors[i]. Returns (n, new_tokens); greedy, and the
        swap is made afresh on every pass (there is no cache to go stale).
        """
        out = np.zeros((ids.shape[0], new_tokens), dtype=np.int64)
        for lo in range(0, ids.shape[0], batch_size):
            sl = slice(lo, lo + batch_size)
            b_ids, b_mask = ids[sl], mask[sl]
            rows = torch.arange(b_ids.shape[0], device=self.device)
            handle = self._hook(layer, rows, cols[sl], vectors[sl])
            try:
                for step in range(new_tokens):
                    nxt = self.model(input_ids=b_ids, attention_mask=b_mask).logits[:, -1].argmax(-1)
                    out[sl, step] = nxt.cpu().numpy()
                    if step + 1 < new_tokens:
                        b_ids = torch.cat([b_ids, nxt[:, None]], dim=1)
                        b_mask = torch.cat([b_mask, torch.ones_like(nxt[:, None])], dim=1)
            finally:
                handle.remove()
            self._done()
        return out

    @torch.no_grad()
    def plain(self, ids: torch.Tensor, mask: torch.Tensor, new_tokens: int = 1,
              batch_size: int = 1024) -> np.ndarray:
        """As ``swapped`` with nothing swapped."""
        out = np.zeros((ids.shape[0], new_tokens), dtype=np.int64)
        for lo in range(0, ids.shape[0], batch_size):
            b_ids, b_mask = ids[lo: lo + batch_size], mask[lo: lo + batch_size]
            for step in range(new_tokens):
                nxt = self.model(input_ids=b_ids, attention_mask=b_mask).logits[:, -1].argmax(-1)
                out[lo: lo + batch_size, step] = nxt.cpu().numpy()
                if step + 1 < new_tokens:
                    b_ids = torch.cat([b_ids, nxt[:, None]], dim=1)
                    b_mask = torch.cat([b_mask, torch.ones_like(nxt[:, None])], dim=1)
            self._done()
        return out

    def text(self, token_rows: np.ndarray) -> list[str]:
        return [self.tok.decode([int(t) for t in row], skip_special_tokens=True) for row in token_rows]
