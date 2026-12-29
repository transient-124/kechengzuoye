"""Data preparation and streaming for experiment 2 (TinyStories, fixed 16k BPE tokenizer).

Pipeline (run once):
    python data.py --shards 3 --train-tokens 300000000 --val-tokens 2000000
Steps:
    1. download TinyStories parquet shards from HuggingFace (hf-mirror by default);
    2. train a byte-level BPE tokenizer with vocab_size=16384 on a fixed story sample;
    3. tokenize stories in a fixed order into uint16 memmaps (train.bin / val.bin),
       separated by <|endoftext|>;
    4. write data/meta.json with token counts, vocab size and shard order.

The data stream is strictly sequential and identical for every run and seed
(outline: "固定 tokenizer、固定数据顺序").
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
RAW_DIR = DATA_DIR / "raw"
REPO_ID = "roneneldan/TinyStories"
EOS_TOKEN = "<|endoftext|>"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


def _get_hf():
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ["HF_ENDPOINT"] = endpoint
    from huggingface_hub import HfApi
    return HfApi()


def _resolve_url(repo_file):
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    return f"{endpoint}/datasets/{REPO_ID}/resolve/main/{repo_file}"


def _remote_size(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        cr = resp.headers.get("Content-Range")
        if cr and "/" in cr:
            return int(cr.split("/")[-1])
        cl = resp.headers.get("Content-Length")
        if cl:
            return int(cl)
    raise RuntimeError(f"cannot determine size for {url}")


def _download_file(url, dest, workers=24, chunk_size=4 * 1024 * 1024):
    """Parallel HTTP Range downloader (hf-mirror throttles single connections)."""
    dest = Path(dest)
    total = _remote_size(url)
    if dest.exists() and dest.stat().st_size == total:
        return dest
    parts_dir = dest.parent / (dest.name + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = (total + chunk_size - 1) // chunk_size

    def fetch(i):
        s = i * chunk_size
        e = min(total - 1, s + chunk_size - 1)
        want = e - s + 1
        part = parts_dir / f"{i:05d}"
        if part.exists() and part.stat().st_size == want:
            return i
        last_err = None
        for _ in range(4):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={s}-{e}", "User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=240) as resp:
                    data = resp.read()
                if len(data) != want:
                    raise IOError(f"short read {len(data)} != {want}")
                part.write_bytes(data)
                return i
            except Exception as ex:
                last_err = ex
                time.sleep(2)
        raise RuntimeError(f"chunk {i} failed: {last_err}")

    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch, i) for i in range(n_chunks)]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            done += 1
            if done % max(1, n_chunks // 8) == 0 or done == n_chunks:
                el = time.time() - t0
                mb = min(done * chunk_size, total) / 1e6
                print(f"[data]   {dest.name}: {done}/{n_chunks} chunks, {mb:.0f}/{total/1e6:.0f} MB, {mb/max(el,1e-9):.2f} MB/s", flush=True)

    tmp = dest.parent / (dest.name + ".assembling")
    with open(tmp, "wb") as out:
        for i in range(n_chunks):
            with open(parts_dir / f"{i:05d}", "rb") as f:
                shutil.copyfileobj(f, out)
    if tmp.stat().st_size != total:
        raise RuntimeError("assembled size mismatch")
    os.replace(tmp, dest)
    shutil.rmtree(parts_dir, ignore_errors=True)
    return dest


def download_shards(n_train_shards=3, force=False):
    """Download TinyStories parquet shards; returns (train_paths, val_path)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    api = _get_hf()
    files = api.list_repo_files(REPO_ID, repo_type="dataset")
    train_files = sorted(f for f in files if "/train-" in f and f.endswith(".parquet"))
    val_files = sorted(f for f in files if "validation" in f and f.endswith(".parquet"))
    if not train_files or not val_files:
        raise RuntimeError(f"unexpected repo listing: {files[:10]}")
    selected = train_files[:n_train_shards]

    paths = []
    for f in selected + [val_files[0]]:
        local = RAW_DIR / Path(f).name
        if local.exists() and not force:
            print(f"[data] already downloaded: {local.name} ({local.stat().st_size/1e6:.1f} MB)", flush=True)
        else:
            t0 = time.time()
            print(f"[data] downloading {f} ...", flush=True)
            _download_file(_resolve_url(f), local)
            print(f"[data] done {local.name} ({local.stat().st_size/1e6:.1f} MB, {time.time()-t0:.0f}s)", flush=True)
        paths.append(str(local))
    return paths[:-1], paths[-1]


def _story_iter(parquet_paths, max_stories=None):
    import pyarrow.parquet as pq
    count = 0
    for path in parquet_paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
            for t in batch.column("text").to_pylist():
                if t:
                    yield t
                    count += 1
                    if max_stories is not None and count >= max_stories:
                        return


def train_tokenizer(parquet_paths, out_path, vocab_size=16384, max_stories=120000):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

    out_path = Path(out_path)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOS_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    t0 = time.time()
    print(f"[data] training BPE tokenizer (vocab={vocab_size}, stories<={max_stories}) ...", flush=True)
    tok.train_from_iterator(_story_iter(parquet_paths, max_stories), trainer=trainer)
    actual = tok.get_vocab_size()
    if actual > 65535:
        raise RuntimeError(f"vocab {actual} does not fit uint16")
    tok.save(str(out_path))
    print(f"[data] tokenizer saved: {out_path} (vocab={actual}, {time.time()-t0:.0f}s)", flush=True)
    return actual


def pretokenize(parquet_paths, tokenizer_path, out_path, max_tokens, batch_size=4096):
    """Tokenize stories in fixed order into a uint16 memmap; returns actual token count."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tok.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise RuntimeError("eos token missing from tokenizer")

    out_path = Path(out_path)
    mm = np.memmap(str(out_path), dtype=np.uint16, mode="w+", shape=(max_tokens,))
    pos = 0
    t0 = time.time()
    stories = 0
    import pyarrow.parquet as pq

    for path in parquet_paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
            texts = [t for t in batch.column("text").to_pylist() if t]
            if not texts:
                continue
            encs = tok.encode_batch(texts, add_special_tokens=False)
            flat = []
            for e in encs:
                flat.extend(e.ids)
                flat.append(eos_id)
                stories += 1
            arr = np.asarray(flat, dtype=np.uint16)
            take = min(len(arr), max_tokens - pos)
            if take > 0:
                mm[pos:pos + take] = arr[:take]
                pos += take
            if pos >= max_tokens:
                break
        if pos >= max_tokens:
            break
    mm.flush()
    del mm
    print(f"[data] tokenized {pos} tokens ({stories} stories) -> {out_path.name} in {time.time()-t0:.0f}s", flush=True)
    return pos


def prepare(shards=3, train_tokens=300_000_000, val_tokens=2_000_000,
            vocab_size=16384, force=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = DATA_DIR / "meta.json"
    tok_path = DATA_DIR / "tokenizer.json"
    train_bin = DATA_DIR / "train.bin"
    val_bin = DATA_DIR / "val.bin"

    if (not force) and meta_path.exists() and tok_path.exists() and train_bin.exists() and val_bin.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("train_tokens", 0) >= train_tokens and meta.get("val_tokens", 0) >= val_tokens:
            print(f"[data] already prepared: {meta}", flush=True)
            return meta

    train_paths, val_path = download_shards(shards, force=False)
    if force or not tok_path.exists():
        actual_vocab = train_tokenizer(train_paths, tok_path, vocab_size=vocab_size)
    else:
        from tokenizers import Tokenizer
        actual_vocab = Tokenizer.from_file(str(tok_path)).get_vocab_size()

    n_train = pretokenize(train_paths, tok_path, train_bin, train_tokens)
    n_val = pretokenize([val_path], tok_path, val_bin, val_tokens)

    meta = {
        "dataset": REPO_ID,
        "train_shards": [Path(p).name for p in train_paths],
        "val_shard": Path(val_path).name,
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "vocab_size": int(actual_vocab),
        "eos_id": int(__import__("tokenizers").Tokenizer.from_file(str(tok_path)).token_to_id(EOS_TOKEN)),
        "dtype": "uint16",
        "order": "fixed sequential order of stories as stored in shards, no shuffling",
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[data] meta written: {meta}", flush=True)
    return meta


def load_meta():
    return json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))


class TokenStream:
    """Sequential contiguous stream over a uint16 token memmap (fixed data order)."""

    def __init__(self, bin_path, seq_len, start=0):
        self.path = str(bin_path)
        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.seq_len = int(seq_len)
        self.pos = int(start)

    def __len__(self):
        return len(self.tokens)

    def next_batch(self, batch_size):
        n = int(batch_size) * self.seq_len
        if self.pos + n + 1 > len(self.tokens):
            raise RuntimeError("TokenStream exhausted; increase train_tokens in data preparation")
        chunk = np.asarray(self.tokens[self.pos:self.pos + n + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1].reshape(batch_size, self.seq_len))
        y = torch.from_numpy(chunk[1:].reshape(batch_size, self.seq_len))
        self.pos += n
        return x, y


@torch.no_grad()
def evaluate_loss(model, val_bin, seq_len, batch_size, max_tokens, device="cuda"):
    """Mean token-level cross-entropy on a fixed prefix of the validation stream."""
    arr = np.memmap(str(val_bin), dtype=np.uint16, mode="r")
    n_seqs = min(len(arr) - 1, int(max_tokens)) // seq_len
    model.eval()
    total = 0.0
    ntok = 0
    for i in range(0, n_seqs, batch_size):
        b = min(batch_size, n_seqs - i)
        start = i * seq_len
        chunk = np.asarray(arr[start:start + b * seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1].reshape(b, seq_len)).to(device)
        y = torch.from_numpy(chunk[1:].reshape(b, seq_len)).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss_sum = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                   y.reshape(-1), reduction="sum")
        total += loss_sum.item()
        ntok += b * seq_len
    model.train()
    return total / max(ntok, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shards", type=int, default=3)
    p.add_argument("--train-tokens", type=int, default=300_000_000)
    p.add_argument("--val-tokens", type=int, default=2_000_000)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    prepare(shards=a.shards, train_tokens=a.train_tokens, val_tokens=a.val_tokens,
            vocab_size=a.vocab_size, force=a.force)
