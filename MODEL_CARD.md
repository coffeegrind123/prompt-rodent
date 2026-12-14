---
license: cc-by-nc-sa-4.0
language:
- en
library_name: transformers
pipeline_tag: text-classification
base_model: answerdotai/ModernBERT-base
tags:
- e621
- tagging
- multi-label-classification
- not-for-all-audiences
datasets:
- lodestones/e621-captions
- CaptionEmporium/furry-e621-safe-llama3.2-11b
---

# prompt-rodent tag classifier

A ModernBERT-base multi-label classifier, part of
[prompt-rodent](https://github.com/coffeegrind123/prompt-rodent). It maps an
image description to 18,149 e621 general and species tags, using the names
NoobAI-XL's training data used ("era names"). It is the classifier stage of a
fork of [Prompt Squirrel RAG](https://huggingface.co/spaces/FoodDesert/Prompt_Squirrel_RAG),
trained on all ratings: the original was trained on SFW captions only.

## Files

| File | What |
| --- | --- |
| `model.safetensors`, `config.json`, `tokenizer*.json` | the classifier (fp32) |
| `labels.json` | the 18,149 labels, in output order |
| `classifier_precision_thresholds_calibrated.csv` | per-tag thresholds at 0.95 and 0.90 precision |
| `e621_era.json.gz` | the e621 era table (2024-04-07 snapshot), for mapping tags to era names |
| `retrieval/` | the pipeline's retrieval tables rebuilt from that snapshot: `tags.csv` (tags, categories, counts, aliases), `implications.csv`, `tfidf.joblib` (tag co-occurrence TF-IDF/SVD), `fasttext.bin` (compressed FastText of tags and aliases), `build.json` (the build settings) |
| `training_report.md`, `per_tag.csv` | the run's held-out metrics, overall and per tag |

## Training

- **Start:** initialised from Prompt Squirrel RAG's published classifier,
  encoder and shared head rows.
- **Data:** 2,000,000 posts sampled from:
  - lodestones/e621-captions: every month except 2024-03, 3.4M usable posts
    of all ratings;
  - CaptionEmporium/furry-e621-safe-llama3.2-11b: 0.9M SFW posts.
- **Text:** one caption per post (brief, commission-request, long or
  Midjourney-style).
- **Targets:** the post's general and species tags as era names; labels with
  at least 100 training posts.
- **Run:** one epoch, batch 32, learning rate 3e-5, fp16, seed 42. 62,500
  steps, 174 minutes on one RTX 4090.
- **Excluded from training:**
  - posts whose tags name or imply a minor (the whole post; the patterns are
    `training/unwanted_tags.txt` in the GitHub repository);
  - Gemini refusals;
  - deleted posts;
  - every post in the evaluation sets.
- **Thresholds:** the lowest score whose Wilson lower bound (z = 1) on the
  validation split reaches the target precision. At 0.95: 164 tags, held-out
  median precision 0.953.

The full method and every measurement are in the GitHub repository's `docs/`.

## Results (in the prompt-rodent pipeline, micro F1)

| Set | Prompt Squirrel RAG (Space) | prompt-rodent |
| --- | --- | --- |
| n30 | 0.654 | 0.704 |
| CaptionEmporium SFW, 50 posts | 0.689 | 0.717 |
| lodestones SFW, 30 posts | 0.477 | 0.508 |
| lodestones NSFW, 50 posts | n/a (SFW only) | 0.473 |

n30's and CaptionEmporium's ground truth predates tags NoobAI-XL's data carries
(`mythology`, `mythological_creature`); without that tag family they score
0.709 and 0.728. Details in the repository's `docs/results.md`.

## Use

It is meant to run inside the prompt-rodent pipeline, which adds tags above
the thresholds and passes the top candidates to an LLM selection step. On its
own it is a plain `AutoModelForSequenceClassification` with sigmoid outputs,
labels in `labels.json`. Inputs were up to 160 tokens.

## Content and limitations

- **This model tags explicit sexual content.** Its training data describes
  fictional furry characters, including sexual acts.
- **Minors were excluded** at the data level, as described above. It is not
  intended for, and must not be used for, content involving minors.
- **Tags a caption doesn't state are found less reliably:** sizes, colours of
  body parts, minor details. Recall on explicit tags is about 0.45 in the full
  pipeline.
- **Captions come from LLMs** (Gemini, Llama), and some describe the image
  wrongly.

## Licence

CC BY-NC-SA 4.0. The weights are trained on lodestones/e621-captions (CC
BY-NC-SA 4.0) and CaptionEmporium/furry-e621-safe-llama3.2-11b (CC BY-SA
4.0), and fine-tuned from Prompt Squirrel RAG's classifier (Apache-2.0). The
era table and `retrieval/` are derived from e621's database export of
2024-04-07 (boxingscorpionbagel/e621-2024, MIT) by
`training/build_retrieval.py`.
