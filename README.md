# prompt-rodent

Natural language in, e621 tags out, for prompting e621-trained image models
such as NoobAI-XL. Give it "a grey wolf in a black hoodie reading in a
library"; it returns `anthro, male, solo, wolf, canine, grey_fur, hoodie,
black_hoodie, book, reading, library, …`. Explicit descriptions get explicit
tags.

## Inspired by Prompt Squirrel

prompt-rodent started from FoodDesert's
[Prompt Squirrel RAG](https://huggingface.co/spaces/FoodDesert/Prompt_Squirrel_RAG),
and before it the original [Prompt Squirrel](https://huggingface.co/spaces/FoodDesert/Prompt_Squirrel)
tag corrector. The idea of combining a T5 rewrite, FastText/TF-IDF
retrieval, a tag classifier and a closed-set LLM selection is theirs. So are
the T5 rewriter, the recipe for the retrieval tables (rebuilt here from
NoobAI-XL's own e621 snapshot) and the published classifier this one was
fine-tuned from. prompt-rodent is a fork, not affiliated with or endorsed
by its author. `NOTICE` lists exactly which files come from the Space and how
each was changed.

### What's different

| | Prompt Squirrel RAG | prompt-rodent |
| --- | --- | --- |
| Ratings | SFW only, by design: 789 tags and anything rated explicit are filtered out | all ratings; no filter |
| Classifier | ModernBERT trained on SFW CaptionEmporium captions, 6,395 labels | fine-tuned from it on ~2M posts of all ratings (lodestones + CaptionEmporium), 18,149 labels |
| Auto-add thresholds | lowest threshold reaching 0.95 validation precision (held-out: ~0.87–0.89) | Wilson lower bound (held-out: 0.953); NSFW tags at 0.90 |
| Selection prompt | "only tags explicitly stated" | the same for safe text; "states or strongly implies" for explicit text, chosen per sentence by the classifier |
| LLM | Mistral-Small-24B via OpenRouter, the Space owner's key | DeepSeek with your own key, optional proxy; a prompt contract against softening explicit tags |
| Tag vocabulary | a tag table, aliases and FastText from older e621 naming, implications from 2023 | all rebuilt from the e621 snapshot NoobAI-XL was trained on (2024-04-07); every output tag is a name NoobAI learned |
| Retrieval search | HNSW approximate search | exact cosine search (no compiled dependency, no approximation) |
| Running it | Gradio Space | headless HTTP service and batch runner, Docker or plain Python, CUDA or CPU |
| Contradictions | `feral` + `anthro` on one character possible | resolved by the classifier on solo posts |
| Evaluation | n30 | n30 plus SFW and NSFW test sets, a separate dev set, era-mapped scoring with a loss breakdown |
| Safety of downloads | pickles loaded as is | pickle allow-list, SHA-256 on every file |

### Scores

| Set (micro F1) | Prompt Squirrel RAG (Space) | prompt-rodent |
| --- | --- | --- |
| n30 (the upstream eval set) | 0.654 | **0.704** |
| CaptionEmporium SFW, 50 posts | 0.689 | **0.717** |
| lodestones SFW, 30 posts | 0.477 | **0.508** |
| lodestones NSFW, 50 posts | n/a (SFW only) | **0.473** |

n30's and CaptionEmporium's ground truth predates tags NoobAI-XL's data
carries (every dragon is `mythological_scalie`, `mythological_creature`,
`mythology` there). Scored without that tag family they are 0.709 and 0.728
(`docs/results.md`, section 7).

How these were measured, and every experiment along the way, including the
ones that didn't work: [`docs/results.md`](docs/results.md) and
[`docs/methodology.md`](docs/methodology.md).

### Each difference in detail

#### Ratings

**Upstream: SFW only, by design, enforced twice.**
- **A hard filter:**
  - `allow_nsfw_tags = False`;
  - `data/corporate_excluded_tags.csv` (789 tags);
  - regex blocks;
  - a word-rating table.
- **SFW-only training data:** the classifier and the T5 learned from
  CaptionEmporium's SFW captions.

So switching the filter off alone was not enough: the published models gave
only 0.32 recall on explicit tags.

**prompt-rodent: all ratings.** The filter is gone. The NSFW list is still
used, but only to decide how hard to look for those tags.

#### The classifier

| | upstream | prompt-rodent |
| --- | --- | --- |
| Base | ModernBERT-base | the upstream classifier (encoder and shared head rows) |
| Training captions | CaptionEmporium, SFW | lodestones/e621-captions (all ratings, Gemini) + CaptionEmporium, 2M posts sampled from 4.3M |
| Labels | 6,395 | 18,149 (every era tag with ≥ 100 posts) |
| Unwanted content | n/a (SFW data) | every post with a tag in `training/unwanted_tags.txt` dropped from all splits; the shipped list excludes minors |

On lodestones NSFW 50, F1 went 0.431 → 0.457 and explicit-tag recall 0.32 →
0.37 from the classifier alone, with SFW sets within noise.

#### Auto-add thresholds

Upstream adds a classifier tag without the LLM when its score clears a
per-tag threshold for 0.95 precision. The CSV's columns imply the threshold is
the lowest one whose validation precision reaches 0.95. Measured on held-out
data, those tags' median precision was 0.87–0.89: picking the edge of a noisy
curve overfits the val split.

prompt-rodent picks the lowest threshold whose **Wilson lower bound** (z = 1)
reaches the target: held-out median 0.953.

Tags on the NSFW list use a **0.90** target. Captions leave out much of what
an explicit image shows, and the classifier, at a known precision, finds it
better than the LLM can from wording. This was the one lever that raised
precision and recall together ([`docs/results.md`](docs/results.md), section 5).

#### The selection prompt

Upstream tells the LLM to select tags "only when they are explicitly stated"
and "not based on implication". That is right for SFW text and wrong for
explicit text: a caption names an act and leaves out what the act entails.

prompt-rodent chooses per sentence:
- **upstream's prompt** when the classifier sees nothing explicit;
- **a lenient one** ("states or strongly implies") when it auto-adds an
  NSFW-list tag.

Using the lenient prompt everywhere cost 0.06 F1 on n30. Gating it kept SFW
level and raised explicit-tag recall from 0.37 to 0.45.

#### The LLM

| | upstream | prompt-rodent |
| --- | --- | --- |
| Model | Mistral-Small-24B via OpenRouter | DeepSeek (deepseek-chat) |
| Key | the Space owner's | yours, per request or server-wide |
| Network | direct | direct, or through any proxy (with per-call session rotation) |
| Prompts | upstream's | upstream's, prefixed with a content contract ([`docs/deepseek-prompts.md`](docs/deepseek-prompts.md)) |

The same models scored higher in this pipeline than in the Space on every SFW
set: n30 0.734 against 0.654. The likely causes are the LLM and exact
retrieval.

#### Tag names

NoobAI-XL learned e621 tags by their names around 2024. prompt-rodent maps
training targets, ground truth and output through an era table (e621's
2024-04-07 snapshot, its aliases, and later renames; `rodent/era.py`). A tag
renamed since then is emitted by the name the image model knows.

#### Tag vocabulary and retrieval tables

Retrieval maps each rewrite phrase to tags through FastText, a tag table with
aliases and post counts, and a TF-IDF/SVD model of tag co-occurrence. Upstream's
TF-IDF came from e621's 2024-04-14 dump, but its tag table (`fluffyrock_3m.csv`),
aliases and FastText use older e621 naming, and its implications are from
2023-07-20. Against NoobAI-XL's snapshot (e621, 2024-04-07):

- 451 retrievable tags had a different name in NoobAI's data (`pussy_juice` for
  `vaginal_fluids`, `<3` for `heart_symbol`, `fennec` for `fennec_fox`), so they
  came out under names the image model never saw;
- 2,373 general and species tags NoobAI learned could never be retrieved
  (`mythological_scalie` with 314k posts, `true_fox`, `dock_(anatomy)`).

`training/build_retrieval.py` rebuilds all four from that snapshot: upstream's
TF-IDF recipe, and FastText trained on the snapshot's 3.97M posts with the same
alias-substitution method. On the dev set this kept F1 within noise and raised
species recall by 4 points (`docs/results.md`, section 7). Every output tag
also passes through the era table, so whatever stage produced it, it comes out
under the name NoobAI learned.

#### Retrieval search

Upstream searches the TF-IDF/SVD tag matrix with HNSW (approximate). The
matrix is small enough that one query is a single matrix-vector product, so
prompt-rodent searches it exactly. That removes the approximation and the
compiled hnswlib dependency.

#### Structural contradictions

The upstream structural stage picks body types from a "pick all that apply"
group and sometimes returns `feral` and `anthro` for one character.
prompt-rodent keeps the one the classifier rates higher when the post is
`solo`. No solo post in 380 ground-truth posts carries both.

#### Running it

| | upstream | prompt-rodent |
| --- | --- | --- |
| Interface | Gradio Space; its API endpoint only works when called in the page's own sequence | one HTTP endpoint (`POST /tags`) and a batch runner |
| Where | Hugging Face Space (CPU) | Docker or plain Python, CUDA or CPU |
| Downloads | from the Space repo | `fetch_assets.py`: pinned commit, SHA-256 per file |
| Pickles | loaded as is | loaded through an allow-list of 9 classes |

#### Evaluation

| | upstream | prompt-rodent |
| --- | --- | --- |
| Sets | n30 (30 SFW sentences) | n30, CaptionEmporium SFW 50, lodestones SFW 30 and NSFW 50, a 300-post dev set for tuning |
| Scoring | raw tag names | era-mapped micro P/R/F1, recall by kind (species, gender, count, explicit), where explicit tags were lost |
| Discipline | n/a | tune on dev, check the test sets once per candidate; noise measured (±0.004) |

#### Optional levers kept for experiments

All off by default, each measured in [`docs/results.md`](docs/results.md):
- extra NSFW-only classifier candidates;
- a probability floor for candidates;
- co-occurrence expansion;
- DeepSeek proposing its own candidates.

## Run it

You need Docker, a DeepSeek API key, and ideally an NVIDIA GPU (8 GB VRAM is
plenty; CPU works but is slower).

```bash
git clone https://github.com/coffeegrind123/prompt-rodent && cd prompt-rodent
docker build -t prompt-rodent .          # add --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu for CPU
docker volume create rodent-assets
docker run --rm -v rodent-assets:/assets prompt-rodent python fetch_assets.py --dest /assets   # ~1.15 GB, hash-checked
docker run -d --name rodent --gpus all -p 8790:8790 -v rodent-assets:/assets:ro prompt-rodent
curl localhost:8790/tags -H "X-DeepSeek-Key: sk-..." \
  -d '{"text": "a grey wolf in a black hoodie reading in a library"}'
```

The models take about a minute to load. `GET /health` returns 200 once they
are ready.

Without Docker: Python 3.12, `pip install torch` (from PyTorch's index for
your CUDA), then `pip install -r requirements.txt`. Run
`python fetch_assets.py`, then
`RODENT_ASSET_DIR=assets/space python -m rodent.server`.

### API

`POST /tags` with JSON `{"text": "...", "llm": true, "more_explicit": false}`
and the header `X-DeepSeek-Key`. `"more_explicit": true` offers DeepSeek up to
30 extra explicit-tag candidates for that request: more explicit tags found,
at some precision (on the dev set, explicit-tag recall 0.51 → 0.59, F1 0.515 →
about 0.50).

| Status | Meaning |
| --- | --- |
| 200 | `{"tags": [...], "stages": {...}, "timings": {...}, "llm": {"calls", "usage"}}` |
| 400 | bad body, or text over 4,000 characters |
| 401 | no key, or DeepSeek rejected it |
| 402 | the DeepSeek account has no balance |
| 502 | DeepSeek failed |
| 503 | still loading |

`stages` shows what each step contributed (rewrite, structural, classifier,
candidates, selected, implied). `"llm": false` skips both LLM stages: no key
needed, lower quality.

### Settings (environment)

| Variable | Default | |
| --- | --- | --- |
| `RODENT_ASSET_DIR` | `/assets/space` | the Space's files, from `fetch_assets.py` |
| `RODENT_CLASSIFIER_DIR` | `<asset dir>/../model` | the classifier |
| `RODENT_T5_DIR` | the Space's published T5 | the rewriter |
| `RODENT_RETRIEVAL_DIR` | `<asset dir>/../model/retrieval` | the NoobAI-era retrieval tables; the Space's originals only when that is missing |
| `RODENT_ERA_TABLE` | `<classifier dir>/e621_era.json.gz` | every output tag is mapped to its NoobAI name through it; tags NoobAI never had are dropped |
| `RODENT_DEVICE` | `auto` | `cuda`, `cpu` or `auto` |
| `RODENT_PORT` | `8790` | |
| `RODENT_DEEPSEEK_KEY` | unset | a server-side default key; the header wins |
| `RODENT_DEEPSEEK_MODEL` | `deepseek-chat` | a `*reasoner*` model also gets the role-immersion marker (`docs/deepseek-prompts.md`) |
| `RODENT_DEEPSEEK_PROXY` | unset (direct) | proxy URL. `{session}` and `{country}` are filled per call, for rotating proxies |
| `RODENT_DEEPSEEK_PROXY_COUNTRIES` | `US` | comma list for `{country}` |
| `RODENT_DEEPSEEK_REQUIRE_PROXY` | unset | `1`: never call DeepSeek directly |
| `PSQ_SELECT_PROMPT_VARIANT` | `auto` | `auto` / `implied` / `explicit` selection prompt |
| `PSQ_TAG_CLASSIFIER_AUTO_PRECISION` | `0.95` | precision target for tags added without the LLM |
| `PSQ_TAG_CLASSIFIER_AUTO_PRECISION_NSFW` | `0.9` | the same, for NSFW-list tags |
| `PSQ_TAG_CLASSIFIER_CANDIDATE_TOP_K` | `20` | classifier candidates offered to selection |
| `PSQ_TAG_CLASSIFIER_EXTRA_NSFW_K` | `0` | extra NSFW-only candidates at or above `PSQ_TAG_CLASSIFIER_EXTRA_NSFW_MIN_PROB` (`0.02`); `30` gives the highest explicit-tag recall at some precision |
| `PSQ_TAG_CLASSIFIER_CANDIDATE_MIN_PROB` | `0` | also offer every tag at or above this probability, up to `PSQ_TAG_CLASSIFIER_CANDIDATE_CAP` (`80`) |
| `PSQ_COOC_PATH` | unset | co-occurrence expansion table (`training/build_cooccurrence.py`), at most `PSQ_COOC_MAX_ADDED` (`40`) tags added |
| `PSQ_LLM_PROPOSE` | unset | `1`: DeepSeek also proposes candidates (one more call; measured no gain) |
| `PSQ_MIN_TAG_COUNT` | `100` | ignore tags with fewer e621 posts |

Downloads and training: `RODENT_MODEL_REPO` / `RODENT_MODEL_REVISION` and
`RODENT_DATA_REPO` / `RODENT_DATA_REVISION` override the pinned Hugging Face
repositories, and `RODENT_UNWANTED_TAGS` points the dataset build at another
unwanted-tags list. The `PSQ_PROBE_*` and `*_OPENROUTER_*` names in `psq_rag/`
are upstream's experiment switches, unused here.

### As a Hugging Face Space

`space/` holds a Gradio page for the same request (`rodent/service.py`):
description, the visitor's own DeepSeek key (optionally remembered in their
browser, encrypted), *More explicit tags*, and a `/tags` API endpoint. It runs
on the free CPU tier: on 2 cores the local stages take a median 2.4 to 3.2 s
per sentence, plus DeepSeek's answer time. To deploy your own:

```bash
pip install huggingface_hub
HF_TOKEN=hf_... python space/publish.py --repo <you>/prompt-rodent
```

`publish.py` assembles the Space (code, `space/Dockerfile`, `space/README.md`)
and replaces the Space's files with it; the image downloads and hash-checks the
models at build time. `python space/publish.py --dry-run DIR` only assembles it.

## Train your own

The whole training pipeline is reproducible from one script, in Docker:

```bash
reproduce/reproduce.sh                  # downloads the exact training input, trains, calibrates, compares
reproduce/reproduce.sh --data source    # rebuilds that input from the raw caption datasets, checked identical
reproduce/reproduce.sh --evaluate       # also scores the full pipeline with DeepSeek (RODENT_DEEPSEEK_KEY)
```

To leave out more content from your own model, add patterns to
`training/unwanted_tags.txt` (one regex per line, e.g. `scat|feces`) and run
with `--data source`. A post carrying any matching tag is dropped, and a
matching tag is never predicted. The shipped list excludes anything that names
or implies a minor. An edited list makes a custom build, which the script
reports as such instead of comparing it with the release.

What's pinned, and what is only close (the GPU training itself isn't
bit-deterministic): [`docs/training.md`](docs/training.md). The training
data is published as
[ubi39lo/prompt-rodent-data](https://huggingface.co/datasets/ubi39lo/prompt-rodent-data).

## Layout

| Path | |
| --- | --- |
| `rodent/` | the pipeline (`pipeline.py`), request handling (`service.py`), HTTP server, era names, batch runner, pickle guards |
| `psq_rag/` | Prompt Squirrel RAG's retrieval and LLM modules; changes marked `rodent:` |
| `training/` | dataset builder, classifier and T5 trainers, threshold calibration, retrieval-table builder, co-occurrence table, data download and checks; `reference/` holds the pinned months, exclusions and hashes |
| `reproduce/` | `reproduce.sh`: the full training pipeline in Docker |
| `eval/` | evaluation sets with their licences, the scorer, the dev-set builder; `reference/` holds the release's own runs |
| `docs/` | method, results, DeepSeek prompts, how to reproduce the classifier |
| `space/` | the Hugging Face Space: Gradio page, Dockerfile, Space card, publish script |
| `fetch_assets.py` | downloads the Space's files (pinned commit) and the classifier, checking hashes |

## Evaluate

```bash
docker run --rm --gpus all -v rodent-assets:/assets -v "$PWD/runs:/runs" -e RODENT_DEEPSEEK_KEY=sk-... \
  prompt-rodent python -m rodent.batch /runs/mine.json eval/sets/n30.json eval/sets/ce50.json
docker run --rm -v rodent-assets:/assets -v "$PWD/runs:/runs" prompt-rodent python -m eval.score \
  --era /assets/model/e621_era.json.gz --nsfw /assets/space/data/corporate_excluded_tags.csv mine=/runs/mine.json
```

Tests (no network, GPU or downloads): `python -m unittest discover -s tests -t .`

## Security

The Space's TF-IDF and FastText files are Python pickles. They load only
through unpicklers that resolve 9 allow-listed classes (`rodent/assets.py`);
anything else aborts the load. Every downloaded file is checked against a
SHA-256 in `fetch_assets.py`. The models are safetensors. Your DeepSeek key
is never logged.

## Content

prompt-rodent tags explicit sexual content of fictional characters. Its
training data excluded every post whose tags name or imply a minor, and it is
not for content involving minors.

## Licences

- **Code:** Apache-2.0 (`LICENSE`). `NOTICE` lists what comes from Prompt
  Squirrel RAG and what was changed.
- **The classifier:** CC BY-NC-SA 4.0, following its training captions (see
  its model card).
- **The evaluation sets:** their sources' licences (`eval/sets/README.md`).
