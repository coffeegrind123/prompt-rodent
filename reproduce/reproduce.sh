#!/usr/bin/env bash
# Rebuild the released prompt-rodent classifier from scratch, in Docker.
#
#   reproduce/reproduce.sh [--data built|source] [--retrieval] [--evaluate] [--smoke]
#                          [--volume NAME] [--image NAME] [--no-build]
#
# Steps, each skipped when its output is already complete (so a stopped run
# can simply be started again):
#   1. build the image (CUDA 13.0 torch; same pinned packages as the release)
#   2. download the Space's files and the upstream classifier training starts
#      from, pinned to one commit and hash-checked; the released classifier
#      too, to compare against
#   3. training data:
#        built  (default) download the exact training input the release used
#                3.4 GB, hash-checked
#        source  download the raw captions at their pinned revisions (21.9 GB),
#                map tags to era names, build and mix them exactly as the
#                release was built, and check the result is identical
#      Edit training/unwanted_tags.txt to exclude more content; that needs
#      --data source, and the result is a custom build, not the release's data.
#   4. train the classifier with the release's command and seed
#      (about 3 h on an RTX 4090, ~7 GB VRAM, ~5 GB RAM)
#   5. calibrate the auto-add thresholds
#   6. compare it with the released classifier, offline
#   7. --retrieval: download e621's 2024-04-07 export (1.25 GB) and rebuild the
#      retrieval tables (training/build_retrieval.py; about 4 h on CPU, mostly
#      FastText), then compare them with the released ones
#   8. --evaluate: run the full pipeline (DeepSeek, your key) over the test and
#      dev sets with your classifier, and score it next to the release's runs
#
# Needs: Docker with the NVIDIA runtime (an NVIDIA GPU), about 15 GB free on
# the Docker disk for --data built, 60 GB for --data source.
# Environment (none of it is stored anywhere):
#   HF_TOKEN                 optional, for Hugging Face downloads
#   RODENT_DEEPSEEK_KEY      required for --evaluate
#   RODENT_DEEPSEEK_PROXY, RODENT_DEEPSEEK_PROXY_COUNTRIES, RODENT_DEEPSEEK_REQUIRE_PROXY
#                            optional, see the README
# --smoke trains on a few thousand rows instead, to check the wiring in minutes.
set -euo pipefail

DATA=built
EVALUATE=0
RETRIEVAL=0
SMOKE=0
VOLUME=rodent-train
IMAGE=prompt-rodent
BUILD=1
while [ $# -gt 0 ]; do
  case "$1" in
    --data) DATA=$2; shift 2 ;;
    --evaluate) EVALUATE=1; shift ;;
    --retrieval) RETRIEVAL=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    --volume) VOLUME=$2; shift 2 ;;
    --image) IMAGE=$2; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    -h|--help) sed -n '2,41p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
case "$DATA" in built|source) ;; *) echo "--data must be built or source" >&2; exit 2 ;; esac
if [ "$EVALUATE" = 1 ] && [ -z "${RODENT_DEEPSEEK_KEY:-}" ]; then
  echo "--evaluate needs RODENT_DEEPSEEK_KEY in the environment" >&2; exit 2
fi

REPO=$(cd "$(dirname "$0")/.." && pwd)
step() { printf '\n== %s\n' "$*"; }

# Everything lives on one volume mounted at /data, with the layout the release
# was built in: the mix records its input paths (/data/full_lode, ...), so the
# same paths give byte-identical outputs.
run() {
  docker run --rm --gpus all --shm-size=2g -v "$VOLUME:/data" \
    -e RODENT_ASSET_DIR=/data/space -e HF_TOKEN="${HF_TOKEN:-}" "$@"
}

step "1. image"
if [ "$BUILD" = 1 ]; then docker build -t "$IMAGE" "$REPO"; fi
docker volume create "$VOLUME" >/dev/null
docker run --rm -u 0 -v "$VOLUME:/data" "$IMAGE" chown rodent:rodent /data

step "2. the Space's files, the upstream classifier, the released classifier"
run "$IMAGE" python fetch_assets.py --dest /data --upstream-classifier

step "3. training data ($DATA)"
RELEASE_UNWANTED=$(sed -n 's/^RELEASE_UNWANTED_SHA256 = "\(.*\)"$/\1/p' "$REPO/training/verify_build.py")
if [ "$(sha256sum < "$REPO/training/unwanted_tags.txt" | cut -d' ' -f1)" != "$RELEASE_UNWANTED" ]; then
  echo "training/unwanted_tags.txt differs from the release's: building custom training data"
  if [ "$DATA" = built ]; then
    echo "the downloadable training input was filtered with the release's list; use --data source" >&2; exit 2
  fi
fi
if [ "$DATA" = built ]; then
  run "$IMAGE" python -m training.fetch_data built --dest /data
else
  run "$IMAGE" python -m training.fetch_data source --dest /data
  if ! run "$IMAGE" python -m training.verify_build --root /data >/dev/null 2>&1; then
    run "$IMAGE" sh -c '
      set -e
      mkdir -p /data/work
      MONTHS=$(grep -v "^#" training/reference/lode_months.txt)
      python -I training/build_dataset.py tags /data/work/lode_tags.json $MONTHS
      python -m rodent.era lookup /data/model/e621_era.json.gz /data/work/lode_tags.json /data/work/era_full.json
      python -I training/build_dataset.py build /data/work/era_full.json training/reference/exclude_ids.json /data/full_lode $MONTHS
      python -I training/build_dataset.py tags /data/work/ce_tags.json /data/ce/train.jsonl.gz
      python -m rodent.era lookup /data/model/e621_era.json.gz /data/work/ce_tags.json /data/work/era_all.json
      python -I training/build_dataset.py build /data/work/era_all.json training/reference/exclude_ids.json /data/ce_built /data/ce/train.jsonl.gz
      python -I training/build_dataset.py mixfull /data/mix_full /data/full_lode /data/ce_built:1000000'
  fi
  run "$IMAGE" python -m training.verify_build --root /data
fi

UPSTREAM=/data/space/models/finetune/tag-classifier-modernbert-full
OUT=/data/models/classifier
SIZE=(--max-train-samples 2000000 --max-val-samples 3000 --max-test-samples 3000)
CAL=()
if [ "$SMOKE" = 1 ]; then
  OUT=/data/models/classifier-smoke
  SIZE=(--max-train-samples 3000 --max-val-samples 300 --max-test-samples 300)
  CAL=(--max-rows 2000)
fi

step "4. train ($OUT)"
if run "$IMAGE" test -f "$OUT/model.safetensors"; then
  echo "already trained; delete $OUT on the volume to train again"
else
  # The release's command (docs/training.md); --network none: training needs nothing outside.
  run --network none "$IMAGE" python -m training.train_tag_classifier \
    --train-source full --full-train /data/mix_full/full.jsonl.gz --split-dir /data/mix_full/splits \
    --caption-fields caption_short,caption_medium,caption_long,caption_mj \
    --caption-field-weights 0.4,0.25,0.15,0.2 \
    --model-name-or-path "$UPSTREAM" --init-head-from "$UPSTREAM" \
    --output-dir "$OUT" --analysis-dir "/data/runs/$(basename "$OUT")" \
    --min-full-count 100 "${SIZE[@]}" \
    --batch-size 32 --grad-accum 1 --epochs 1 --lr 3e-5 --seed 42 \
    --local-files-only --checkpoint-every-steps 5000 --keep-last-checkpoints 2
fi

step "5. thresholds"
run --network none -e RODENT_CLASSIFIER_DIR="$OUT" "$IMAGE" \
  python -m training.calibrate_thresholds /data/mix_full/splits --min-val-pos 100 "${CAL[@]}"

step "6. compare with the released classifier"
run --network none "$IMAGE" python -m training.compare_model "$OUT" /data/model

if [ "$RETRIEVAL" = 1 ]; then
  step "7. retrieval tables from NoobAI-XL's e621 snapshot"
  run "$IMAGE" python -m training.fetch_data retrieval --dest /data
  if ! run "$IMAGE" test -f /data/retrieval/fasttext.bin; then
    run --network none "$IMAGE" python -m training.build_retrieval /data/era_src /data/retrieval --threads 4
  fi
  run --network none "$IMAGE" python -m training.compare_retrieval /data/retrieval /data/model/retrieval
fi

if [ "$EVALUATE" = 1 ]; then
  step "8. evaluate with DeepSeek (test and dev sets)"
  run -e RODENT_CLASSIFIER_DIR="$OUT" -e RODENT_DEEPSEEK_KEY \
    -e RODENT_DEEPSEEK_PROXY -e RODENT_DEEPSEEK_PROXY_COUNTRIES -e RODENT_DEEPSEEK_REQUIRE_PROXY \
    "$IMAGE" sh -c 'mkdir -p /data/eval && python -m rodent.batch /data/eval/mine.json \
      eval/sets/n30.json eval/sets/ce50.json eval/sets/lode_sfw30.json eval/sets/lode_nsfw50.json \
      eval/sets/dev_nsfw.json eval/sets/dev_sfw.json'
  run --network none "$IMAGE" python -m eval.score --era /data/model/e621_era.json.gz \
    --nsfw /data/space/data/corporate_excluded_tags.csv \
    release=eval/reference/test_sets.json release_dev=eval/reference/dev_sets.json mine=/data/eval/mine.json
fi

step "done: your classifier is in $OUT on the volume $VOLUME"
