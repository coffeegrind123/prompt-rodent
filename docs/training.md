# Reproducing the classifier

What it took to make the released classifier, as commands. Every step runs in
the image (`docker build -t prompt-rodent .`) with a data volume mounted at
`/data`. Training needs no network (`--network none`). Times are for one RTX
4090; the full run used about 5 GB of RAM and 7 GB of VRAM.

```bash
docker volume create rodent-data
run() { docker run --rm --gpus all -v rodent-data:/data -w /opt/rodent prompt-rodent "$@"; }
```

## 1. Downloads

- **The Space's files and the era table:**
  `python fetch_assets.py --dest /data/assets`. The classifier itself is
  downloaded too unless you add `--skip-model`, so pass that when you are
  about to train your own.
- **The caption months** from
  `https://huggingface.co/datasets/lodestones/e621-captions/resolve/main/<YYYY-MM>_grouped.jsonl`
  into `/data/lode/`. Skip `2024-03`: the lode test sets come from it. All 214
  months are about 50 GB.
- **CaptionEmporium/furry-e621-safe-llama3.2-11b**
  (`https://huggingface.co/datasets/CaptionEmporium/furry-e621-safe-llama3.2-11b`)
  into `/data/ce/`.

## 2. Era names

```bash
run python -I training/build_dataset.py tags /data/work/tags.json /data/lode/*.jsonl /data/ce/*.jsonl.gz
run python -m rodent.era lookup /data/assets/model/e621_era.json.gz /data/work/tags.json /data/work/era.json
```

## 3. Training data

The evaluation posts must never enter training:

```bash
run python -c "import json,glob; json.dump(sorted({str(r['id']) for f in glob.glob('eval/sets/*.json') for r in json.load(open(f))}), open('/data/work/exclude_ids.json','w'))"
```

Then build each source and mix them:

```bash
run python -I training/build_dataset.py build /data/work/era.json /data/work/exclude_ids.json /data/built/lode /data/lode/*.jsonl
run python -I training/build_dataset.py build /data/work/era.json /data/work/exclude_ids.json /data/built/ce /data/ce/*.jsonl.gz
run python -I training/build_dataset.py mixfull /data/mix_full /data/built/lode /data/built/ce
```

What the build does:
- drops a row when Gemini refused, the post was deleted, or any tag names or
  implies a minor;
- maps tags to era names and keeps general and species tags;
- splits by a hash of the post id.

With all months this gave 3,415,857 lodestones posts and 922,286
CaptionEmporium posts.

## 4. Classifier

It starts from the published classifier: the encoder, plus the head rows for
the labels both share.

```bash
P=/data/assets/space/models/finetune/tag-classifier-modernbert-full   # fetch it from the Space first, see below
run python -m training.train_tag_classifier \
  --train-source full --full-train /data/mix_full/full.jsonl.gz --split-dir /data/mix_full/splits \
  --model-name-or-path $P --init-head-from $P --output-dir /data/models/classifier \
  --min-full-count 100 --max-train-samples 2000000 \
  --caption-fields caption_short,caption_medium,caption_long,caption_mj \
  --caption-field-weights 0.4,0.25,0.15,0.2 \
  --batch-size 32 --grad-accum 1 --lr 3e-5 --epochs 1 --seed 42 --checkpoint-every-steps 5000
```

`fetch_assets.py` doesn't download the published classifier, because the
service doesn't need it. Get it from the same Space revision, under
`models/finetune/tag-classifier-modernbert-full/`.

The run: 18,149 labels, 62,500 steps, 174 minutes.

## 5. Thresholds

```bash
run env RODENT_CLASSIFIER_DIR=/data/models/classifier python -m training.calibrate_thresholds /data/mix_full/splits
```

This writes `classifier_precision_thresholds_calibrated.csv` with rows at
0.95 and 0.90 precision: the lowest threshold whose Wilson lower bound
(z = 1) on the val split reaches the target. Each row also reports precision
on the test split. At 0.95: 164 tags, test median 0.953.

## 6. Optional: co-occurrence table

Only for `PSQ_COOC_PATH`, which is off by default:

```bash
run python -m training.build_cooccurrence /data/built/lode/splits/train.jsonl /data/assets/space/data/corporate_excluded_tags.csv /data/work/cooc_nsfw.json --posts 600000
```

## 7. T5 rewriter

The released pipeline uses the published T5. `training/train_t5_rewrite.py`
is the upstream trainer, patched for transformers 5, with chunked
tokenisation and rating balance (`--balance-ratings`). `results.md`,
section 2, has the four retrains, none of which beat the published one.

## 8. Score it

```bash
run env RODENT_DEEPSEEK_KEY=sk-... RODENT_CLASSIFIER_DIR=/data/models/classifier \
  python -m rodent.batch /data/work/dev.json eval/sets/dev_nsfw.json eval/sets/dev_sfw.json
run python -m eval.score --era /data/assets/model/e621_era.json.gz \
  --nsfw /data/assets/space/data/corporate_excluded_tags.csv mine=/data/work/dev.json
```
