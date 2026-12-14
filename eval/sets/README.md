# Evaluation sets

Each file is a list of `{"id", "text", "gt"}`: an e621 post id, the
description the pipeline gets, and the post's ground-truth e621 tags. `gt` is
compared after mapping both sides to era names (`rodent/era.py`), by
`eval/score.py`.

| File | Posts | Source of text and tags | Licence | How drawn |
| --- | --- | --- | --- | --- |
| `n30.json` | 30 | Prompt Squirrel RAG's own evaluation set (`data/eval_results/shareable.csv` in the Space) | Apache-2.0 | as published |
| `ce50.json` | 50 | [CaptionEmporium/furry-e621-sfw-7m-hq](https://huggingface.co/datasets/CaptionEmporium/furry-e621-sfw-7m-hq), `caption_llm_4` | CC BY-SA 4.0 | 60 seeded offsets (seed 20261213), the first 50 not in n30 |
| `lode_sfw30.json` | 30 | [lodestones/e621-captions](https://huggingface.co/datasets/lodestones/e621-captions), month 2024-03, `brief_summary`, rating s | CC BY-NC-SA 4.0 | seeded sample (seed 20261213) |
| `lode_nsfw50.json` | 50 | the same, rating e | CC BY-NC-SA 4.0 | the same |
| `dev_sfw.json` | 100 | the classifier data's test split (lodestones months and CaptionEmporium), `caption_short`, rating s | CC BY-NC-SA 4.0 | `eval/build_dev_sets.py`, seed 20261214 |
| `dev_nsfw.json` | 200 | the same, rating e | CC BY-NC-SA 4.0 | the same |

- **Tuning vs checking.** `dev_*` are for tuning. The other four are checked
  once per finished change, so they stay honest.
- **Isolation.** None of these posts is in the classifier's training data:
  - the 2024-03 month was left out of training;
  - the test sets' ids were excluded from every split;
  - the dev sets come from the held-out test split.
- **What counts as ground truth.**
  - `lode_*` and `dev_*` keep only general and species tags, as the training
    targets do.
  - `n30` and `ce50` keep every tag their source lists.
- **No minors.** Posts whose tags name or imply a minor were never drawn.
- **Explicit content.** The NSFW sets contain explicit descriptions of
  fictional adult characters.
