# Methodology

How prompt-rodent works, what it changes in Prompt Squirrel RAG and why, and
how every number in `results.md` was measured.

## The task

A user describes an image in a sentence ("a grey wolf in a black hoodie reading
in a library"). The output is the e621 tags an image model trained on e621 (here
NoobAI-XL) understands for that image: count, species, body type, gender,
clothing, pose, setting, and, for explicit descriptions, the explicit tags.
Tags must be real e621 tags, ideally the names the image model saw in its
training data.

## The pipeline

Prompt Squirrel RAG's design, run headless (`rodent/pipeline.py`):

1. **Preprocess.** Short comma- or period-separated items, and exact 1–2-gram
   matches of tag names and aliases.
2. **Stage 1, three things concurrently:**
   - a fine-tuned t5-small rewrites the sentence into tag-like phrases;
   - an LLM picks "structural" statements (count, body type, gender, clothing
     state) from a fixed numbered list;
   - a ModernBERT multi-label classifier scores every label.
3. **Auto-add.** Classifier tags above a calibrated per-tag threshold are added
   directly.
4. **Retrieval.** FastText and TF-IDF/SVD find candidate tags for the rewrite
   phrases. The classifier's top tags join the candidates.
5. **Selection.** The LLM picks indices from the numbered candidates. It cannot
   invent a tag.
6. **Implications.** e621's implication table adds parent tags.

The output is every selected and auto-added tag, plus their implications.

## What prompt-rodent changes

The full comparison with Prompt Squirrel RAG, stage by stage, is in the
README ("What's different"). The sections below give the method behind the
changes that needed measuring.

## Era names

NoobAI-XL learned e621 as it was around 2024. Since then e621 has renamed tags
(`young_adult` became `adult`) and merged others into aliases. An image model
knows a tag only by its training-era name, so:

- training targets, ground truth and predictions are all mapped to era names
  (`rodent/era.py`): the tag itself if it had posts in e621's 2024-04-07
  snapshot, else its alias, else the name it was renamed from;
- only general and species tags are training targets, because character,
  artist, copyright and meta tags can't be read from a caption.

## Retrieval tables

Retrieval needs four tables:
- a tag table with categories, post counts and aliases;
- FastText vectors for tags and aliases;
- a TF-IDF/SVD model of tag co-occurrence;
- e621's implications.

Upstream's came from mixed dates, so its vocabulary didn't match NoobAI's
(README, "Tag vocabulary"). `training/build_retrieval.py` rebuilds all four
from the e621 export NoobAI-XL was trained on: `boxingscorpionbagel/e621-2024`,
2024-04-07, hash-pinned in `training/reference/source_sha256.txt`.

- **Tag table:** every tag on a live post, its category, how many live posts
  carry it, and the active aliases pointing to it. Same format as upstream's
  `fluffyrock_3m.csv`.
- **TF-IDF:** upstream's notebook recipe (`predict_all_tags_from_dump.ipynb`).
  - One document per token, counting the tokens it co-occurs with on a post.
  - The vocabulary is every token on at least 200 posts: tags (artists as
    `by_<name>`), `rating:<r>`, and `score: <n>` from the favourite count.
  - idf = log((N+1)/(df+1)), then a TruncatedSVD to 300 dimensions,
    `random_state=42`.
  - Computed with one sparse matrix product instead of upstream's Python
    loops. 22,310 tokens, against upstream's 22,385 from the 2024-04-14 dump.
- **FastText:** the method described for upstream's model.
  - Each post's tags are one document.
  - Each tag is swapped for a random alias of it with probability 0.1, so a
    tag and its aliases learn similar vectors.
  - Tags are shuffled, since their order on e621 is alphabetical.
  - gensim FastText: 300 dimensions, window 10, 5 epochs, seed 42. The
    vocabulary of 273,341 words is pruned and compressed to the 100,000 most
    frequent.
  - About 4 hours on 4 CPU threads.
- **Implications:** the snapshot's active implications (48,095).

### Era names on the way out

Whatever stage a tag comes from, the pipeline maps it through the era table
at the end:
- a renamed or aliased tag gets the name NoobAI learned;
- a tag the snapshot never carried is dropped and listed in
  `stages.not_era`.

Upstream's NSFW list uses older names for 11 tags (`pussy_juice`, `outdoor_sex`,
…). The NSFW rules, meaning the gate and the 0.90 auto-add target, also match
their era names, because those are the classifier's labels.

## Training data

`training/build_dataset.py` builds the data from two caption sources:

- **lodestones/e621-captions** (CC BY-NC-SA 4.0): Gemini captions for e621
  posts of every rating, in monthly files. All 214 months except 2024-03 (the
  test sets come from it) give 3,415,857 usable posts: 1.90M explicit, 0.63M
  questionable, 0.88M safe.
- **CaptionEmporium/furry-e621-safe-llama3.2-11b** (CC BY-SA 4.0): SFW only;
  the data the published models were trained on. Mixing it back in keeps the
  models from drifting away from its caption style. 922,286 training posts.

Rules:

- **Rows dropped:** Gemini refused (no captions), the post was deleted, or any
  tag matches `training/unwanted_tags.txt`; the shipped list catches anything
  naming or implying a minor. The filter drops the whole post, not just the
  tag, and a matching tag is never a target.
- **Test posts never enter any split.**
- **Splits:** train / val / test by a hash of the post id, so every caption of
  one post lands in the same split.
- **Captions:** four per post (brief summary, commission request, regular
  summary, Midjourney-style summary).

## The classifier

- **Start:** ModernBERT-base, initialised from the published classifier. Its
  head rows are copied for the labels both share.
- **Data:** 2,000,000 posts reservoir-sampled from the mix, one caption per
  post, weighted 0.40 short / 0.25 request / 0.15 long / 0.20 Midjourney.
- **Labels:** 18,149 (every era tag with at least 100 training posts). The
  published classifier has 6,395.
- **Run:** one epoch, 62,500 steps at batch 32, learning rate 3e-5. 174 minutes
  on one RTX 4090.

### Thresholds

The classifier adds a tag without the LLM only when its score passes that
tag's threshold, calibrated on the val split to a precision target.

- **The published CSV's rule ("edge")** is the lowest threshold whose
  validation precision reaches the target. On held-out rows its tags fell
  short: median precision 0.87–0.89 for a 0.95 target. The edge of a
  cumulative precision curve is partly luck.
- **`calibrate_thresholds.py` uses a Wilson lower bound instead** (z = 1): the
  lowest threshold whose bound reaches the target. At 0.95: 164 tags, held-out
  median precision 0.953.
- **NSFW-list tags** (the upstream Space's own `corporate_excluded_tags.csv`)
  use a 0.90 target by default; the rest use 0.95.

### The T5 rewriter

Four retrained T5s were each at best even with the published checkpoint. The
published one is kept. Details in `results.md`:

- trained on the Gemini captions as they come, it found more NSFW tags but put
  sexual phrases on SFW text;
- trained on rating-balanced data: no better;
- mixed with the original data: partly recovered.

The published checkpoint is named `n30best`, i.e. it was selected on n30, so
any retrain starts behind there.

## Selection prompt

The upstream selection prompt says to pick tags "only when they are
explicitly stated" and "not based on implication". Captions of explicit images
name an act and leave out the body parts, fluids and positions it entails.
Under that rule they are rejected.

- **The lenient prompt** accepts tags the description states or strongly
  implies. It raised NSFW-tag recall a lot.
- **Applied to every sentence, it cost SFW precision:** n30 F1 0.728 → 0.666.
  DeepSeek added plausible tags to safe sentences.
- **So it is gated per request** (`PSQ_SELECT_PROMPT_VARIANT=auto`): the
  lenient prompt when the classifier auto-adds an NSFW-list tag at its
  calibrated precision, upstream's strict prompt otherwise.
- **How well the gate separates:**
  - it fires on 91% of explicit dev posts and 82% of lode_nsfw50;
  - it fires on 2/30 n30 sentences and 7/50 of ce50;
  - some "safe" posts do show nudity.

## Evaluation

- **Sets** (`eval/sets/`; provenance and licences in its README):
  - n30, the upstream project's own set;
  - ce50, CaptionEmporium SFW;
  - lode_sfw30 and lode_nsfw50, lodestones 2024-03;
  - dev_sfw and dev_nsfw, the classifier data's held-out test split.
- **Metric:** micro precision, recall and F1 over all posts of a set, after
  both sides are mapped to era names.
- **NSFW-tag recall:** recall restricted to ground-truth tags on the upstream
  NSFW list. This is "how many explicit tags it found".
- **Noise:** two identical runs differ by at most ±0.004 F1 on any set (DeepSeek
  at temperature 0 is still not deterministic). Differences under about 0.01
  are not results.
- **Tune on dev, check once on test.** Every lever was tuned on the 300 dev
  posts. The four test sets were run once per finished candidate, so they were
  not fitted.
- **Loss breakdown.** For each ground-truth NSFW tag, `eval/score.py` reports
  where it was lost:
  - never offered to selection;
  - offered but not picked;
  - hit (auto-added, selected, or implied).

  This decided which lever to try next (`results.md`).

## Running the measurements

`rodent.batch` runs the pipeline over set files. `eval.score` scores any number
of runs side by side. Commands are in the README.

On the 4090 a dev run takes 30–60 minutes (300 sentences, mostly waiting on
DeepSeek). It costs about $0.10 at DeepSeek's list prices, around $0.0003 per
sentence.
