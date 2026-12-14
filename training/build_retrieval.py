"""Build the retrieval tables from NoobAI-XL's own e621 snapshot.

    python -m training.build_retrieval <src dir> <out dir> [--limit N] [--threads 6]

<src dir> holds e621's db export of 2024-04-07 (boxingscorpionbagel/e621-2024,
the snapshot NoobAI-XL was trained on; training/fetch_data.py retrieval
downloads it): posts-, tags-, tag_aliases- and tag_implications-2024-04-07.csv.gz.
<out dir> gets what psq_rag/retrieval/state.py reads, in the formats the
upstream files used:

  tags.csv           tag,category,count,"alias,alias,..."  every tag on a live
                     post, its e621 category, posts carrying it, and the active
                     aliases that point to it (replaces fluffyrock_3m.csv)
  implications.csv   the active implications (replaces tag_implications-2023-07-20.csv)
  tfidf.joblib       tag co-occurrence TF-IDF, reduced by SVD to 300 dimensions
                     (replaces tf_idf_files_420.joblib)
  fasttext.bin       FastText over the posts' tag sets, compressed
                     (replaces e621FastTextModel010Replacement_small.bin)

The upstream files mixed sources: the TF-IDF came from e621's 2024-04-14 dump,
but the tag table, aliases and FastText from older e621 naming, so 2,373
general and species tags NoobAI learned (mythological_scalie, true_fox, ...)
could never be retrieved, and 451 tags came out under names NoobAI never saw
(docs/results.md). Here everything comes from the one snapshot.

Recipes:
  TF-IDF  upstream's (predict_all_tags_from_dump.ipynb in the Space): one
          document per tag counting the tags it co-occurs with on a post; the
          vocabulary is every token on at least 200 posts, where a post's
          tokens are its tags (artists prefixed "by_"), "rating:<r>" and
          "score: <round(10 * min(1, log(fav_count + 1) / 10))>";
          idf = log((N + 1) / (df + 1)); TruncatedSVD(300, random_state=42).
          Computed with one sparse product instead of upstream's Python loops.
  FastText the method described for the upstream model: each post's tags as a
          document, each tag swapped for a random alias of it with
          probability 0.1, so a tag and its aliases land close together. Tags
          are shuffled (their order on e621 is alphabetical), then gensim
          FastText, pruned and compressed with compress-fasttext.
Deleted posts are skipped. Everything random is seeded (SEED).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import random
import sys
import time
from array import array
from collections import defaultdict
from pathlib import Path

import numpy as np

SNAPSHOT = "2024-04-07"
SEED = 42
TFIDF_MIN_POSTS = 200
SVD_DIMS = 300
ALIAS_SWAP = 0.1
FT_DIM = 300
FT_WINDOW = 10
FT_EPOCHS = 5
FT_MIN_COUNT = 5
FT_BUCKET = 1_000_000
FT_KEEP_VOCAB = 100_000
FT_KEEP_NGRAMS = 100_000
ARTIST = 1


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gz_rows(path: Path):
    csv.field_size_limit(10_000_000)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def score_token(fav_count: str) -> str:
    value = min(1.0, math.log(int(fav_count or 0) + 1) / 10)
    return f"score: {round(value * 10)}"


class Posts:
    """Every live post's tags as ids into `names`, in one flat array (a few
    hundred MB for 4M posts, where lists of strings would need over 10 GB)."""

    def __init__(self, src: Path, limit: int):
        self.names: list = []
        ids: dict = {}
        self.indptr, self.tag_ids = array("q", [0]), array("i")
        self.rating, self.fav = [], array("i")
        for row in gz_rows(src / f"posts-{SNAPSHOT}.csv.gz"):
            if row.get("is_deleted") == "t":
                continue
            for t in row["tag_string"].split():
                i = ids.get(t)
                if i is None:
                    i = ids[t] = len(self.names)
                    self.names.append(t)
                self.tag_ids.append(i)
            self.indptr.append(len(self.tag_ids))
            self.rating.append(row["rating"])
            self.fav.append(int(row["fav_count"] or 0))
            if len(self.rating) % 500_000 == 0:
                log(f"  {len(self.rating)} posts")
            if limit and len(self.rating) >= limit:
                break
        self.ids = ids

    def __len__(self):
        return len(self.rating)

    def tags_of(self, p: int):
        return self.tag_ids[self.indptr[p]:self.indptr[p + 1]]


def write_tag_table(src: Path, out: Path, posts: Posts) -> dict:
    categories = {r["name"]: int(r["category"]) for r in gz_rows(src / f"tags-{SNAPSHOT}.csv.gz")}
    per_id = np.bincount(np.frombuffer(posts.tag_ids, dtype=np.int32), minlength=len(posts.names))
    counts = {posts.names[i]: int(n) for i, n in enumerate(per_id) if n}
    aliases = defaultdict(list)
    for r in gz_rows(src / f"tag_aliases-{SNAPSHOT}.csv.gz"):
        if r["status"] == "active" and r["consequent_name"] in counts:
            aliases[r["consequent_name"]].append(r["antecedent_name"])
    with open(out / "tags.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for tag, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            w.writerow([tag, categories.get(tag, 0), n, ",".join(sorted(aliases.get(tag, [])))])
    log(f"tags.csv: {len(counts)} tags, {sum(len(v) for v in aliases.values())} aliases")
    return {"categories": categories, "aliases": aliases}


def write_implications(src: Path, out: Path) -> None:
    n = 0
    with open(out / "implications.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "antecedent_name", "consequent_name", "created_at", "status"])
        for r in gz_rows(src / f"tag_implications-{SNAPSHOT}.csv.gz"):
            if r["status"] == "active":
                w.writerow([r["id"], r["antecedent_name"], r["consequent_name"], r["created_at"], r["status"]])
                n += 1
    log(f"implications.csv: {n} active implications")


def write_tfidf(out: Path, posts: Posts, categories: dict) -> None:
    import joblib
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD

    # Token per tag id (artists as "by_<name>"), then the pseudo tokens.
    token_of = ["by_" + t if categories.get(t) == ARTIST else t for t in posts.names]
    extra = sorted({"rating:" + r for r in posts.rating} | {score_token(str(f)) for f in set(posts.fav)})
    token_id = {t: i for i, t in enumerate(token_of)}
    for t in extra:
        token_id.setdefault(t, len(token_of))
        if token_id[t] == len(token_of):
            token_of.append(t)
    n_tok = len(token_of)
    indptr, indices = array("q", [0]), array("i")
    for p in range(len(posts)):
        row = set(posts.tags_of(p))
        row.add(token_id["rating:" + posts.rating[p]])
        row.add(token_id[score_token(str(posts.fav[p]))])
        indices.extend(sorted(row))
        indptr.append(len(indices))
    x = csr_matrix((np.ones(len(indices), dtype=np.float32), np.frombuffer(indices, dtype=np.int32),
                    np.frombuffer(indptr, dtype=np.int64)), shape=(len(posts), n_tok))
    keep = np.flatnonzero(np.asarray(x.sum(axis=0)).ravel() >= TFIDF_MIN_POSTS)
    vocab = [token_of[i] for i in keep]
    x = x[:, keep]
    log(f"tfidf: {len(vocab)} tokens on >= {TFIDF_MIN_POSTS} posts; co-occurrence product")
    co = (x.T @ x).tocsr()
    del x
    co.setdiag(0)
    co.eliminate_zeros()
    rows = np.flatnonzero(np.diff(co.indptr))
    co = co[rows]
    tf = csr_matrix(co.multiply(1.0 / np.asarray(co.sum(axis=1)).ravel()[:, None]))
    df = np.bincount(co.indices, minlength=co.shape[1])
    n_docs = co.shape[0]
    used = np.flatnonzero(df)
    idf_full = np.log((n_docs + 1) / (df + 1.0))
    tfidf = csr_matrix(tf.multiply(idf_full[None, :]))[:, used].astype(np.float32)
    del co, tf
    log(f"tfidf: matrix {tfidf.shape}, SVD to {SVD_DIMS}")
    svd = TruncatedSVD(n_components=SVD_DIMS, random_state=SEED)
    reduced = svd.fit_transform(tfidf).astype(np.float32)
    terms = [vocab[c] for c in used]
    joblib.dump({
        "idf": {t: float(idf_full[c]) for t, c in zip(terms, used)},
        "tag_to_column_index": {t: i for i, t in enumerate(terms)},
        "row_to_tag": {i: vocab[r] for i, r in enumerate(rows)},
        "reduced_matrix": reduced,
        "svd_model": svd,
    }, out / "tfidf.joblib")
    log(f"tfidf.joblib: {len(rows)} tag rows, {len(terms)} columns")


def write_fasttext(out: Path, posts: Posts, aliases: dict, threads: int) -> None:
    import compress_fasttext
    from gensim.models import FastText

    rng = random.Random(SEED)
    corpus = out / "fasttext_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        for p in range(len(posts)):
            tags = [posts.names[i] for i in posts.tags_of(p)]
            doc = [rng.choice(aliases[t]) if aliases.get(t) and rng.random() < ALIAS_SWAP else t for t in tags]
            rng.shuffle(doc)
            f.write(" ".join(doc) + "\n")
    log(f"fasttext: corpus written; training ({FT_EPOCHS} epochs, {threads} threads)")
    model = FastText(corpus_file=str(corpus), vector_size=FT_DIM, window=FT_WINDOW, min_count=FT_MIN_COUNT,
                     epochs=FT_EPOCHS, bucket=FT_BUCKET, workers=threads, seed=SEED)
    log(f"fasttext: vocabulary {len(model.wv.key_to_index)}; compressing")
    small = compress_fasttext.prune_ft_freq(model.wv, new_vocab_size=FT_KEEP_VOCAB, new_ngrams_size=FT_KEEP_NGRAMS,
                                            pq=True)
    small.save(str(out / "fasttext.bin"))
    corpus.unlink()
    log(f"fasttext.bin: {len(small.key_to_index)} words")


def _gensim_progress() -> None:
    """gensim reports training progress through logging, which is off by default."""
    import logging

    logging.basicConfig(format="[%(asctime)s] %(message)s", level=logging.INFO)
    for name in ("gensim.models.word2vec", "gensim.models.fasttext"):
        logging.getLogger(name).setLevel(logging.INFO)


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0, help="only the first N live posts (a quick test)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--skip-fasttext", action="store_true")
    args = ap.parse_args(argv[1:])
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    log("reading posts")
    posts = Posts(src, args.limit)
    log(f"{len(posts)} live posts")
    table = write_tag_table(src, out, posts)
    write_implications(src, out)
    write_tfidf(out, posts, table["categories"])
    if not args.skip_fasttext:
        _gensim_progress()
        write_fasttext(out, posts, table["aliases"], args.threads)
    (out / "build.json").write_text(json.dumps({
        "snapshot": SNAPSHOT, "posts": len(posts), "limit": args.limit, "seed": SEED,
        "tfidf_min_posts": TFIDF_MIN_POSTS, "svd_dims": SVD_DIMS, "alias_swap": ALIAS_SWAP,
        "fasttext": {"dim": FT_DIM, "window": FT_WINDOW, "epochs": FT_EPOCHS, "min_count": FT_MIN_COUNT,
                     "bucket": FT_BUCKET, "keep_vocab": FT_KEEP_VOCAB, "keep_ngrams": FT_KEEP_NGRAMS},
    }, indent=1))
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
