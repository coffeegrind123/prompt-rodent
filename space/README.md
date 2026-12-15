---
title: Prompt Rodent
emoji: 🐿️
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Plain-language descriptions to e621 tags for NoobAI-XL
models:
  - ubi39lo/prompt-rodent
tags:
  - not-for-all-audiences
  - e621
  - tagging
  - noobai
---

# Prompt Rodent

Describe an image in plain words and get e621 tags for NoobAI-XL and other
models trained on e621, SFW and explicit. Output tags use the names
NoobAI-XL learned.

- **Your own DeepSeek key.** The two LLM stages run on DeepSeek with the key
  you paste. It is used for your request only, never logged (only a masked
  form) and never stored on the server. *Remember the key* keeps it in your
  browser's local storage, nowhere else.
- **More explicit tags.** Asks the classifier for up to 30 extra explicit
  candidates: more explicit tags found (59% instead of 51% on the test set),
  with a few more that don't fit.
- **API.** The `/tags` endpoint takes the description, your key and the
  checkbox, e.g. with `gradio_client`:

  ```python
  from gradio_client import Client
  prompt, tags, info = Client("ubi39lo/prompt-rodent").predict(
      "a red fox girl in a blue sweater", "sk-...", False, api_name="/tags")
  ```

Runs on CPU; a conversion takes a few seconds plus DeepSeek's answer time.
Source, method and measurements:
[github.com/coffeegrind123/prompt-rodent](https://github.com/coffeegrind123/prompt-rodent).

## Licences

Code: Apache-2.0, a fork of FoodDesert's
[Prompt Squirrel RAG](https://huggingface.co/spaces/FoodDesert/Prompt_Squirrel_RAG)
(`NOTICE` lists what comes from it). The tag classifier and tables in
[ubi39lo/prompt-rodent](https://huggingface.co/ubi39lo/prompt-rodent):
CC BY-NC-SA 4.0, see the model card.
