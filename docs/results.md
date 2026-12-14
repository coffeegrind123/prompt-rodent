# Results

Every number here is micro F1 against ground-truth e621 tags, era-mapped
(`methodology.md`), unless a row says otherwise. Two identical runs differ by
up to ±0.004. "NSFW-tag recall" counts only ground-truth tags on the upstream
NSFW list.

## Where it ends up

| Set | Prompt Squirrel RAG (Space) | DeepSeek alone + tag filter | Published models, filter off | **prompt-rodent** |
| --- | --- | --- | --- | --- |
| n30 | 0.654 | 0.523 | 0.734 | **0.704** |
| ce50 (SFW) | 0.689 | 0.591 | 0.718 | **0.717** |
| lode_sfw30 | 0.477 | 0.407 | 0.507 | **0.508** |
| lode_nsfw50 | n/a (SFW only) | 0.365 | 0.431 | **0.473** |
| NSFW-tag recall, lode_nsfw50 | 0.00 | 0.30 | 0.32 | **0.46** |

- **The prompt-rodent column is the current release**, with retrieval rebuilt
  from NoobAI-XL's snapshot (section 7).
- **n30 and ce50 count 2024 tags against it.** Their ground truth predates
  tags NoobAI's data carries (`mythology`, `mythological_creature`). With that
  tag family left out of the scoring, ce50 is 0.728 and n30 0.709.
- **The release before the retrieval rebuild** scored 0.728 / 0.729 / 0.506 /
  0.472 on these four sets.

- **"Prompt Squirrel RAG (Space)"** is the live Space, called as its page calls
  it.
- **"DeepSeek alone"** asks deepseek-chat for 15–35 tags and keeps those the
  era table knows.
- **"Published models, filter off"** is this pipeline with the Space's own
  classifier and T5 and no SFW filter.
- **The pipeline itself beats the Space on SFW even with the same models.** The
  likely reasons are DeepSeek in place of Mistral-Small-24B for the two LLM
  stages, and exact retrieval in place of HNSW.

## How it got there

### 1. The pipeline without its SFW filter (published models)

| Set | published | published, run again |
| --- | --- | --- |
| n30 | 0.734 | 0.738 |
| ce50 | 0.718 | 0.721 |
| lode_sfw30 | 0.507 | 0.510 |
| lode_nsfw50 | 0.431 | 0.427 |
| NSFW-tag recall | 0.32 | 0.30 |

Recall by kind on lode_nsfw50: species 0.76, gender 0.70, count 0.87, **NSFW
0.32**.

### 2. Retraining on all ratings (pilot: 3 months, 107k posts)

All with the published T5 unless named:

- **cls-a:** our classifier, trained on the pilot.
- **t5-a:** a T5 trained on the months as they come (56% explicit).
- **t5-b:** a T5 trained on rating-balanced rows.
- **t5-c:** a T5 trained on the pilot mixed 1:1 with CaptionEmporium.
- **t5-d:** t5-c, gentler (lr 3e-5, 2,000 steps).

| Set | published | cls-a | t5-a | t5-b | t5-c | t5-d |
| --- | --- | --- | --- | --- | --- | --- |
| n30 | 0.734 | 0.720 | 0.682 | 0.685 | 0.699 | 0.716 |
| ce50 | 0.718 | 0.714 | 0.701 | 0.685 | 0.706 | 0.701 |
| lode_sfw30 | 0.507 | 0.499 | 0.507 | 0.505 | 0.501 | 0.499 |
| lode_nsfw50 | 0.431 | **0.450** | 0.454 | 0.446 | 0.446 | 0.446 |
| NSFW-tag recall | 0.32 | 0.34 | **0.43** | 0.40 | 0.40 | 0.36 |
| NSFW-list tags on ce50 / sfw30 | 12 / 17 | 14 / 18 | 19 / 20 | 23 / 19 | 16 / 18 | 19 / 16 |

- **t5-a found the most NSFW tags but wrote sexual phrases into SFW
  rewrites:** `erection` for a wolf holding a guitar,
  `presenting_hindquarters` for a fox in a collar.
- **Balancing ratings (t5-b) didn't fix it.** The SFW loss is caption style,
  not rating bias. n30 and ce50 are CaptionEmporium captions, and a T5 tuned on
  Gemini captions writes more phrases at lower precision.
- **The published T5 is kept.**

### 3. Threshold rule (pilot classifier mixed with CaptionEmporium, cls-b)

| Set | cls-b, edge thresholds | cls-b, Wilson z = 1 |
| --- | --- | --- |
| n30 | 0.718 | **0.736** |
| ce50 | 0.719 | 0.712 |
| lode_sfw30 | 0.516 | 0.514 |
| lode_nsfw50 | 0.444 | 0.443 |

Edge thresholds' held-out median precision was 0.87 against a 0.95 target;
Wilson's was 0.949.

### 4. Full data (2M posts, 18,149 labels): the released classifier

| Set | published | cls-b (Wilson) | **full (Wilson)** |
| --- | --- | --- | --- |
| n30 | 0.734 | 0.736 | 0.728 |
| ce50 | 0.718 | 0.712 | 0.721 |
| lode_sfw30 | 0.507 | 0.514 | 0.514 |
| lode_nsfw50 | 0.431 | 0.443 | **0.457** |
| NSFW-tag recall | 0.32 | 0.34 | **0.37** |

### 5. Raising NSFW recall (dev set: 200 explicit, 100 safe posts)

The baseline's NSFW losses on dev_nsfw:
- **45% never offered** to selection;
- **14% offered but not picked.**

The never-offered tags were the common ones: `nude`, `nipples`, `penis`,
`butt`, `anus`, `pussy`, `sex`. About half of them have no support in the
caption's words at all.

| Variant (each adds to the row it names) | NSFW F1 | NSFW-tag R | SFW F1 | never offered / offered, not picked |
| --- | --- | --- | --- | --- |
| baseline (section 4) | 0.489 | 0.41 | 0.533 | 45% / 14% |
| lenient selection prompt | 0.511 | 0.49 | 0.527 | 45% / 7% |
| + DeepSeek contract | 0.509 | 0.49 | 0.524 | 45% / 6% |
| + classifier top-K 60 (was 20) | 0.509 | 0.54 | 0.512 | 30% / 17% |
| + candidates ≥ 0.1 probability + co-occurrence expansion | 0.508 | 0.54 | 0.513 | 22% / 24% |
| + 30 extra NSFW-only classifier candidates | 0.502 | **0.59** | 0.524 | 13% / 28% |
| + DeepSeek proposing tags (one more call) | 0.507 | 0.54 | 0.515 | 36% / 10% |
| + NSFW auto-add at 0.90 precision | **0.516** | 0.52 | **0.527** | 42% / 5% |
| NSFW auto-add 0.90 + NSFW-only extras | 0.506 | 0.59 | 0.523 | |
| gated prompt + NSFW auto-add 0.90 | 0.515 | 0.51 | 0.526 | |
| **the same, without the marker on deepseek-chat (default)** | 0.510 | 0.51 | 0.524 | 43% / 6% |

- **Widening the candidates moves tags from "never offered" to "offered, not
  picked" without raising F1.** Past the prompt change, each extra correct
  NSFW tag costs about one wrong one.
- **The calibrated auto-add is the one lever that gained precision and recall
  together.** The classifier knows its per-tag precision; the LLM has to guess
  from wording.
- **DeepSeek proposals doubled completion tokens for no gain.** The option is
  kept, off.
- **The NSFW-only extras give the highest NSFW-tag recall** (0.59) at a small
  F1 cost: `PSQ_TAG_CLASSIFIER_EXTRA_NSFW_K=30` if recall matters more than
  precision.

### 6. Test sets, once per candidate

| Set | section 4 | lenient prompt everywhere + auto-add 0.90 | **gated (default)** |
| --- | --- | --- | --- |
| n30 | 0.728 | 0.666 | **0.728** |
| ce50 | 0.721 | 0.709 | **0.729** |
| lode_sfw30 | 0.514 | 0.501 | 0.506 |
| lode_nsfw50 | 0.457 | 0.474 | **0.472** |
| NSFW-tag recall | 0.37 | 0.46 | **0.45** |

- **The lenient prompt everywhere cost n30 0.06**, with precision down from
  0.60 to 0.51. Gating removes that loss.
- **lode_sfw30's −0.008 is about 2× the noise.** Several of its "safe" posts
  show nudity, and the gate fires on 8 of 30.

### 7. Retrieval rebuilt from NoobAI-XL's snapshot

The retrieval tables were rebuilt from e621's 2024-04-07 export
(`methodology.md`, "Retrieval tables"; README, "Tag vocabulary"). A filter was
added at the same time: tags of e621's invalid and lore categories, and meta
tags about the file rather than the picture (`animated`, sound, resolution,
years), are never offered or output. The rebuilt tables had offered `animated`
from words like "lively".

| Set | Before | Rebuilt tables | **Rebuilt + filter (released)** |
| --- | --- | --- | --- |
| dev explicit, F1 | 0.511 | 0.514 | **0.515** |
| dev safe, F1 | 0.525 | 0.522 | **0.524** |
| dev species recall, explicit / safe | 0.83 / 0.80 | 0.87 / 0.84 | **0.86 / 0.84** |
| lode_nsfw50 | 0.472 | 0.476 | **0.473** |
| lode_sfw30 | 0.506 | 0.507 | **0.508** |
| ce50 | 0.729 | 0.715 | **0.717** (0.728 without the mythology family) |
| n30 | 0.728 | 0.697 | **0.704** (0.709 without it) |

- **Before** is the release with the old tables plus the era-name output pass
  and the NSFW-list fix, both of which scored within noise of the previous
  release.
- **Every output tag is now a NoobAI name.** The era pass had nothing left to
  drop; with the old tables it dropped 12 tags on the dev set, mostly `by_`
  artist spellings. Species recall rose 3–4 points.
- **Most of the ce50 drop was a ground-truth age mismatch.** NoobAI's snapshot
  tags every dragon `mythological_scalie` → `mythological_creature` →
  `mythology` (e621 retagged early in 2024: `mythological_creature` went from
  166 posts in the old table to 589,928). CaptionEmporium's tags predate that.
- **n30 is lower by about 0.02**, through precision: about one more plausible
  but unlisted tag per sentence, such as `blue_shorts`, `spread_wings` or
  `confident`. n30 is 30 sentences, the upstream project's own tuning set, and
  the T5 rewriter kept here is its checkpoint chosen on n30 with the old
  tables. The dev set and the larger test sets show no loss.

## Reproducing the classifier

A full rerun of `reproduce/reproduce.sh` against the release (`training.md`):
- the same 18,149 labels;
- held-out F1 0.2834 vs 0.2832;
- 169 vs 164 tags with a 0.95 threshold;
- 93% overlap of auto-added tags on the evaluation descriptions.

Not bit-identical, because GPU training isn't deterministic.

## The role-immersion marker on deepseek-chat

The marker (`deepseek-prompts.md`) controls a reasoning model's thinking
phase. Measured on 20 explicit dev captions with deepseek-chat writing tags:

| | replies with the monologue in the answer | replies left with no tags | tags in total |
| --- | --- | --- | --- |
| with the marker | 19 / 20 | 4 / 20 | 715 |
| without | 0 / 20 | 0 / 20 | 905 |

So it is sent only to reasoning models. On the dev set the pipeline scored the
same with and without it (0.515 vs 0.510, within noise).

## Other observations

- **`nsfw` is selected on about 22% of explicit dev posts in every variant.**
  It's an e621 tag of the "invalid" category, so it counts as a false positive.
  NoobAI does know the token, so it is left in.
- **Cost:** about 1.8k input and 115 output tokens per sentence, about
  $0.0003–0.0005 at DeepSeek's list prices.
- **Speed:** 3–8 s per sentence on a 4090, mostly the two DeepSeek calls.
- **Earlier comparison.** Before this work, prompt2tag
  (Thouph/prompt2tag-qwen2-0.5b-v0.1) scored F1 0.28–0.36 on these sets. On
  short sentences it returned up to 157 tags, mostly sexual.
