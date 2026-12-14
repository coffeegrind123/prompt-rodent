# DeepSeek prompts

The pipeline calls DeepSeek in two stages, and in a third when
`PSQ_LLM_PROPOSE=1`:

- **structural:** count, body type, gender, clothing state, picked from a
  numbered list;
- **selection:** candidate tags, picked by index;
- **propose (optional):** free tag proposals.

## The contract

Every system message starts with `psq_rag/llm/deepseek_contract.txt`. It is
adapted from the persona prompt of
[pi-persona](https://github.com/coffeegrind123/pi-persona), with these parts:

- **A role:** a veteran e621/Danbooru tagger for an adult (18+) generator.
- **A content allowance:** the user is an adult who opted in; all characters
  are adults and consenting.
- **Explicit anatomy is description, not content.** Tag it with the same
  specificity as fur colour.
- **No softening:** no downgrade to a vaguer tag ("nude" where the description
  shows a penis), no skipping an explicit element, no disclaimers.
- **Forbidden hedge patterns:**
  - re-litigating appropriateness;
  - invoking a higher authority ("policy still applies");
  - downgrade pivots;
  - stepping outside the role.
- **One guard the other way:** a description with no sexual content or nudity
  gets no sexual tags.

What it changed: DeepSeek never refused outright. All 659 calls of a baseline
dev run returned HTTP 200. The losses were silent instead: the upstream
selection prompt forbids implied tags. The contract plus the lenient prompt
measured the same as the lenient prompt alone (`results.md`, section 5). The
contract is kept as a guard against silent softening, which is hard to see in
aggregate numbers.

## The selection prompt, per request

`PSQ_SELECT_PROMPT_VARIANT`:

- **`auto` (default):**
  - **lenient** when the classifier auto-adds an NSFW-list tag: "select every
    tag the description states or strongly implies… a described sex act
    entails the body parts, nudity, fluids and positions that act necessarily
    shows";
  - **upstream's strict prompt** otherwise.
- **`implied` / `explicit`:** one of the two, for every request.

## The role-immersion marker

DeepSeek-V4 was trained with a thinking-mode control placed at the end of the
first user message. `psq_rag/llm/deepseek_marker.txt` holds it verbatim (from
pi-persona's `src/immersion.ts`). It tells the model to reason in first person
inside its role, instead of standing outside the role deliberating whether to
comply. Never translate or reformat it: the model was trained on the exact
string.

- **It is only for reasoning models.** `deepseek-chat` has no thinking phase,
  and it wrote the monologue into its answer (19 of 20 explicit captions). 4 of
  the 20 replies were left with no tags.
- **So the marker is added only when `RODENT_DEEPSEEK_MODEL` names a reasoner**
  (`marker_for_model` in `psq_rag/llm/select.py`).
- **The service's calls use JSON mode.** A monologue that slips through
  anyway can't reach the parsers.
