"""Bro: streaming trainer for a ~10M-parameter char transformer.

Reads the corpus through memory maps (never loads it whole), trains a
configurable number of steps, and saves a resumable checkpoint. The step
counter lives in the checkpoint json so chained runs accumulate.
"""
import argparse
import glob
import io
import json
import math
import mmap
from pathlib import Path

import numpy as np

from .network import Config, Transformer
from .optim import Adam
from .tokenizer import CharTokenizer

CONTEXT = 512


def corpus_files(pattern="corpus/part*.txt"):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit("no corpus files found for pattern " + pattern)
    return files


class StreamingCorpus:
    """Random windows straight from mmap'd corpus files."""

    def __init__(self, files, vocab_chars, seed=0):
        self.rng = np.random.default_rng(seed)
        self.stoi = {c: i for i, c in enumerate(vocab_chars)}
        self.maps = []
        self.sizes = []
        for path in files:
            f = open(path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if len(mm) > CONTEXT + 2:
                self.maps.append(mm)
                self.sizes.append(len(mm))
        if not self.maps:
            raise SystemExit("all corpus files too small to train on")
        weights = np.array(self.sizes, dtype=np.float64)
        self.weights = weights / weights.sum()
        self.total_bytes = int(sum(self.sizes))

    def _window_ids(self):
        while True:
            i = self.rng.choice(len(self.maps), p=self.weights)
            size = self.sizes[i]
            start = int(self.rng.integers(0, size - CONTEXT - 2))
            raw = self.maps[i][start:start + CONTEXT + 2].decode(
                "utf-8", errors="ignore")
            ids = [self.stoi[c] for c in raw if c in self.stoi]
            if len(ids) >= CONTEXT + 1:
                return ids[:CONTEXT + 1]

    def batch(self, batch_size):
        x = np.zeros((batch_size, CONTEXT), dtype=np.int64)
        y = np.zeros((batch_size, CONTEXT), dtype=np.int64)
        for b in range(batch_size):
            ids = self._window_ids()
            x[b] = ids[:-1]
            y[b] = ids[1:]
        return x, y


def build_tokenizer(files, sample_bytes=5_000_000):
    with open(files[0], "rb") as f:
        sample = f.read(sample_bytes).decode("utf-8", errors="ignore")
    return CharTokenizer.from_text(sample)


def count_params(params):
    return int(sum(v.size for v in params.values()))


def save_optimizer_state(path, optimizer):
    arrays = {"t": np.array(optimizer.t)}
    for k in optimizer.m:
        arrays["m::" + k] = optimizer.m[k]
        arrays["v::" + k] = optimizer.v[k]
    np.savez_compressed(str(path) + ".adam.npz", **arrays)


def load_optimizer_state(path, optimizer):
    state_path = Path(str(path) + ".adam.npz")
    if not state_path.exists():
        return False
    with np.load(state_path) as z:
        if "t" in z.files:
            optimizer.t = int(z["t"])
        for k in optimizer.m:
            optimizer.m[k] = z["m::" + k].astype(optimizer.m[k].dtype)
            optimizer.v[k] = z["v::" + k].astype(optimizer.v[k].dtype)
    return True


def train(corpus_pattern, out_path, steps, d_model=320, n_layers=8,
          n_heads=8, batch_size=4, lr=3e-4, seed=0, log_every=50):
    files = corpus_files(corpus_pattern)
    out = Path(out_path)

    model = None
    tokenizer = None
    start_step = 0
    if (out.with_name(out.name + ".json")).exists():
        try:
            model, tokenizer = Transformer.load(str(out))
            print(f"loaded checkpoint, tokenizer has {len(tokenizer)} chars")
        except Exception as exc:
            print("checkpoint load failed, starting fresh:", exc)
            model = None

    if model is None:
        tokenizer = build_tokenizer(files)
        config = Config(
            vocab_size=len(tokenizer), d_model=d_model, n_layers=n_layers,
            n_heads=n_heads, context=CONTEXT, use_pos=True,
        )
        model = Transformer(config, rng=np.random.default_rng(seed))
        model.params = {k: v.astype(np.float32)
                        for k, v in model.params.items()}
        print(f"fresh model: {count_params(model.params):,} parameters, "
              f"vocab {len(tokenizer)}")
    else:
        config = model.config
        start_step = read_steps(out)
        print(f"resuming at step {start_step}")

    corpus = StreamingCorpus(files, tokenizer.chars(), seed=seed)
    print(f"corpus: {len(files)} files, {corpus.total_bytes:,} bytes")

    optimizer = Adam(model.params, lr=lr)
    model.params = {k: v.astype(np.float32) for k, v in model.params.items()}
    optimizer.m = {k: v.astype(np.float32) for k, v in optimizer.m.items()}
    optimizer.v = {k: v.astype(np.float32) for k, v in optimizer.v.items()}
    if start_step > 0:
        if load_optimizer_state(out, optimizer):
            print("loaded adam momentum state from previous chunk")
        else:
            print("no adam state found - starting moments fresh")

    for step in range(1, steps + 1):
        x, y = corpus.batch(batch_size)
        loss, grads = model.loss_and_grads(x, y)
        grads = {k: g.astype(np.float32) for k, g in grads.items()}
        optimizer.step(model.params, grads)
        if step % log_every == 0 or step == 1:
            print(f"step {start_step + step}/{start_step + steps}  "
                  f"loss {loss:.4f}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out), tokenizer)
    save_optimizer_state(out, optimizer)
    info_path = out.with_name(out.name + ".json")
    info = json.loads(info_path.read_text())
    info["steps_done"] = start_step + steps
    info["corpus_bytes"] = corpus.total_bytes
    info_path.write_text(json.dumps(info))
    print(f"saved checkpoint to {out} at step {info['steps_done']}")
    return model, tokenizer


def read_steps(out_path):
    info_path = Path(str(out_path) + ".json")
    try:
        return int(json.loads(info_path.read_text()).get("steps_done", 0))
    except Exception:
        return 0


def main():
    parser = argparse.ArgumentParser(description="Bro streaming trainer")
    parser.add_argument("--corpus", default="corpus/part*.txt")
    parser.add_argument("--out", default="checkpoints/bro_v1")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    train(args.corpus, args.out, args.steps, batch_size=args.batch_size,
          lr=args.lr, seed=args.seed, log_every=args.log_every)


if __name__ == "__main__":
    main()
