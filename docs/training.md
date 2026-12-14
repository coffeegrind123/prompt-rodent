# Reproducing the classifier

## One command

```bash
reproduce/reproduce.sh                       # the release's training input, downloaded (3.4 GB)
reproduce/reproduce.sh --data source         # rebuilt from the raw captions (21.9 GB) and checked identical
reproduce/reproduce.sh --retrieval           # also rebuild the retrieval tables from NoobAI-XL's e621 snapshot (about 4 h on CPU)
reproduce/reproduce.sh --evaluate            # also run and score the full pipeline (needs RODENT_DEEPSEEK_KEY)
reproduce/reproduce.sh --smoke               # a few thousand rows, to check the wiring in minutes
```

It needs Docker with an NVIDIA GPU. The script:
- builds the image;
- downloads everything, pinned to exact revisions and checked against
  SHA-256s in `training/reference/`;
- trains with the release's command and seed;
- calibrates the thresholds;
- compares the result with the released classifier;
- with `--evaluate`, scores the whole pipeline next to the release's own
  runs (`eval/reference/`).

All of it happens on one Docker volume (`rodent-train`). Rerunning skips the
steps that are already done.

To exclude more content, add patterns to `training/unwanted_tags.txt` and use
`--data source`. The release's training input was filtered with the shipped
list, so an edited list can't use the download; the script says so, and
reports the rebuild as custom instead of failing its hash check.

Secrets come only from your environment: `HF_TOKEN` (optional),
`RODENT_DEEPSEEK_KEY` (`--evaluate` only), and the optional proxy settings.
Nothing is written to the volume or the repository.

### What is identical, and what is only close

- **Identical, checked by hash:**
  - every input: the Space's files and the upstream classifier at commit
    `8a58b5e`; lodestones at `e31f868`; CaptionEmporium at `893e670`;
  - the era table: it reproduces the release's own era files exactly, for
    672,566 and 114,399 names;
  - the 159 excluded evaluation posts;
  - the month list and its order;
  - with `--data source`, the built training input itself
    (`training/verify_build.py`).
- **Identical by construction:** the training command, the seed (42), the
  package versions (`requirements.txt`, torch 2.14.1), and the sampling of
  2,000,000 posts.
- **Close, not bit-identical:** the trained weights. GPU kernels are not
  deterministic across runs. Measured on a full rerun of `reproduce.sh`
  against the release (2026-12-14, same RTX 4090):

  | | Rerun vs release |
  | --- | --- |
  | Label set | identical (18,149) |
  | Held-out test P / R / F1 at thresholds | 0.1741 / 0.7617 / 0.2834 vs 0.1740 / 0.7609 / 0.2832 |
  | Held-out top-20 precision / recall | 0.7053 / 0.4378 vs 0.7048 / 0.4373 |
  | Tags with a 0.95 threshold | 169 vs 164 (154 shared), median threshold difference 0.0013 |
  | Held-out median precision at 0.95 | 0.953 vs 0.953 |
  | `compare_model.py`: auto-added / top-20 tag overlap, 460 descriptions | 0.932 / 0.905 (the release against itself: 1.000) |

- **DeepSeek is not deterministic either.** `--evaluate` scores vary by about
  ±0.004 F1 between identical runs (`results.md`).

## The steps, by hand

Each runs in the image (`docker build -t prompt-rodent .`) with a volume at
`/data`, as `reproduce.sh` does them:

```bash
run() { docker run --rm --gpus all -v rodent-train:/data -e RODENT_ASSET_DIR=/data/space prompt-rodent "$@"; }
```

### 1. Assets

```bash
run python fetch_assets.py --dest /data --upstream-classifier
```

This gives:
- `/data/space`: the Space's files, plus the upstream classifier training
  starts from;
- `/data/model`: the released classifier and the e621 era table.

### 2. Training data

Either download it, or rebuild it:

```bash
run python -m training.fetch_data built --dest /data       # /data/mix_full, as released
```

```bash
run python -m training.fetch_data source --dest /data      # /data/lode (214 months), /data/ce
MONTHS=$(grep -v '^#' training/reference/lode_months.txt)  # inside the container
python -I training/build_dataset.py tags /data/work/lode_tags.json $MONTHS
python -m rodent.era lookup /data/model/e621_era.json.gz /data/work/lode_tags.json /data/work/era_full.json
python -I training/build_dataset.py build /data/work/era_full.json training/reference/exclude_ids.json /data/full_lode $MONTHS
python -I training/build_dataset.py tags /data/work/ce_tags.json /data/ce/train.jsonl.gz
python -m rodent.era lookup /data/model/e621_era.json.gz /data/work/ce_tags.json /data/work/era_all.json
python -I training/build_dataset.py build /data/work/era_all.json training/reference/exclude_ids.json /data/ce_built /data/ce/train.jsonl.gz
python -I training/build_dataset.py mixfull /data/mix_full /data/full_lode /data/ce_built:1000000
python -m training.verify_build --root /data
```

What the build does:
- drops a post when any tag matches `training/unwanted_tags.txt` (shipped:
  anything naming or implying a minor), when Gemini refused, or when the post
  was deleted;
- maps tags to era names and keeps general and species tags;
- drops the evaluation posts;
- splits by a hash of the post id.

The result: 3,347,135 lodestones and 922,286 CaptionEmporium training posts.

### 3. Classifier

```bash
P=/data/space/models/finetune/tag-classifier-modernbert-full
run python -m training.train_tag_classifier \
  --train-source full --full-train /data/mix_full/full.jsonl.gz --split-dir /data/mix_full/splits \
  --caption-fields caption_short,caption_medium,caption_long,caption_mj \
  --caption-field-weights 0.4,0.25,0.15,0.2 \
  --model-name-or-path $P --init-head-from $P \
  --output-dir /data/models/classifier --analysis-dir /data/runs/classifier \
  --min-full-count 100 --max-train-samples 2000000 --max-val-samples 3000 --max-test-samples 3000 \
  --batch-size 32 --grad-accum 1 --epochs 1 --lr 3e-5 --seed 42 \
  --local-files-only --checkpoint-every-steps 5000 --keep-last-checkpoints 2
```

The release run: 18,149 labels, 62,500 steps, 174 minutes on an RTX 4090.

### 4. Thresholds

```bash
run -e RODENT_CLASSIFIER_DIR=/data/models/classifier python -m training.calibrate_thresholds /data/mix_full/splits --min-val-pos 100
```

This writes rows at 0.95 and 0.90 precision. Each is the lowest threshold
whose Wilson lower bound (z = 1) on the val split reaches the target. At
0.95: 164 tags, test median 0.953.

### 5. Compare, and evaluate

```bash
run python -m training.compare_model /data/models/classifier /data/model
```

The README's "Evaluate" section covers `rodent.batch` and `eval.score`.

## Retrieval tables

`reproduce.sh --retrieval`, or by hand:

```bash
run python -m training.fetch_data retrieval --dest /data          # e621's 2024-04-07 export, 1.25 GB
run python -m training.build_retrieval /data/era_src /data/retrieval --threads 4
run python -m training.compare_retrieval /data/retrieval /data/model/retrieval
```

- `tags.csv`, `implications.csv` and `tfidf.joblib` build deterministically
  and should match the release by hash.
- FastText trains with several threads and isn't bit-reproducible, so it's
  compared by nearest-neighbour overlap on frequent tags.
- The release's build took about 4 hours on 4 CPU threads, nearly all of it
  FastText, at about 2 GB of RAM.

## Not part of the released model

- **The T5 rewriter is the Space's published one.** `training/train_t5_rewrite.py`
  (upstream's, patched) trained the four alternatives in `results.md`,
  section 2; none was better.
- **The co-occurrence table** for `PSQ_COOC_PATH`:
  `python -m training.build_cooccurrence /data/full_lode/splits/train.jsonl /data/space/data/corporate_excluded_tags.csv /data/work/cooc_nsfw.json --posts 600000`
  (needs the `--data source` build).
