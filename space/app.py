"""prompt-rodent as a Hugging Face Space: a description in, e621 tags out.

The page and its API run the same request as the HTTP service
(rodent/service.py). The DeepSeek key is the visitor's own: it is sent with
each request, used for that request only, never logged (only its masked
form) and never stored on the server. The page can remember it in the
visitor's own browser.

Run locally from the repository root, with the assets fetched:

    RODENT_ASSET_DIR=assets/space python space/app.py
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# The Space image copies this file next to rodent/ and psq_rag/; run from the
# repository, those are one directory up.
_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here if (_here / "rodent").is_dir() else _here.parent))

import gradio as gr  # noqa: E402

from rodent import pipeline, service  # noqa: E402
from rodent.assets import verify_assets  # noqa: E402

log = logging.getLogger("rodent")

# What to tell a visitor, by the service's error code.
MESSAGES = {
    "DEEPSEEK_NO_KEY": "Paste your DeepSeek API key first (platform.deepseek.com → API keys).",
    "DEEPSEEK_BAD_KEY": "DeepSeek rejected that API key. Check it on platform.deepseek.com.",
    "DEEPSEEK_NO_BALANCE": "Your DeepSeek account has no balance left. Top it up on platform.deepseek.com.",
    "DEEPSEEK_HTTP": "DeepSeek didn't answer. Try again in a moment.",
    "DEEPSEEK_PROXY_UNCONFIGURED": "This Space requires a proxy for DeepSeek and none is configured.",
    "RODENT_BAD_TEXT": f"Write a description of at most {service.MAX_TEXT} characters.",
}

INTRO = """
# 🐿️ Prompt Rodent

Describe an image in plain words and get **e621 tags** for NoobAI-XL and other
models trained on e621, SFW and explicit. Output tags use the names NoobAI-XL
learned.

Needs your own [DeepSeek API key](https://platform.deepseek.com/api_keys): a
conversion costs a fraction of a cent. The key is used for your request only
and is never logged or stored on the server. Tick *Remember the key* to keep it
in this browser.

Source, method and measured accuracy:
[prompt-rodent on GitHub](https://github.com/coffeegrind123/prompt-rodent).
A fork of FoodDesert's
[Prompt Squirrel RAG](https://huggingface.co/spaces/FoodDesert/Prompt_Squirrel_RAG).
"""

EXAMPLES = [
    "a red fox girl in a blue sweater sitting on a bench in the snow",
    "a muscular grey wolf in a black hoodie leaning against a wall in a neon-lit alley at night",
    "two dragons, one red and one blue, flying over a castle at sunset",
]


def prompt_text(tags):
    """Tags as a prompt: spaces for underscores, parentheses escaped."""
    return ", ".join(t.replace("_", " ").replace("(", "\\(").replace(")", "\\)") for t in tags)


def convert(text, key, more_explicit):
    status, out = service.tag(text, key=key, more_explicit=bool(more_explicit))
    if status != 200:
        raise gr.Error(MESSAGES.get(out.get("code"), out.get("error", "Something went wrong.")))
    tags = out["tags"]
    seconds = out["timings"].get("total", 0)
    return prompt_text(tags), " ".join(tags), f"{len(tags)} tags in {seconds:.1f} s"


def build() -> gr.Blocks:
    with gr.Blocks(title="Prompt Rodent") as demo:
        gr.Markdown(INTRO)
        # An object, never a bare string: Gradio skips writing a falsy value, so
        # an empty string would leave a forgotten key in storage.
        stored_key = gr.BrowserState({"key": ""}, storage_key="prompt_rodent_deepseek_key")
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label="Description", lines=4, max_length=service.MAX_TEXT,
                                  placeholder="a red fox girl in a blue sweater sitting on a bench in the snow")
                more_explicit = gr.Checkbox(
                    label="More explicit tags",
                    info="Up to 30 extra explicit tag candidates: finds more explicit tags "
                         "(59% instead of 51% on the test set), with a few more that don't fit.")
                button = gr.Button("Convert", variant="primary")
            with gr.Column(scale=2):
                key = gr.Textbox(label="DeepSeek API key", type="password", placeholder="sk-...")
                remember = gr.Checkbox(label="Remember the key in this browser")
        prompt_out = gr.Textbox(label="Prompt", lines=4, buttons=["copy"])
        tags_out = gr.Textbox(label="Tags (e621 names)", lines=3, buttons=["copy"])
        info = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=[text])

        button.click(convert, inputs=[text, key, more_explicit], outputs=[prompt_out, tags_out, info],
                     api_name="tags")
        text.submit(convert, inputs=[text, key, more_explicit], outputs=[prompt_out, tags_out, info],
                    api_visibility="private")

        # The key reaches the browser's storage only while "Remember" is ticked.
        def restore(saved):
            k = saved.get("key", "") if isinstance(saved, dict) else ""
            return k, bool(k)

        def save(k, keep):
            return {"key": k if keep else ""}

        demo.load(restore, inputs=[stored_key], outputs=[key, remember], api_visibility="private")
        key.change(save, inputs=[key, remember], outputs=[stored_key], api_visibility="private")
        remember.change(save, inputs=[key, remember], outputs=[stored_key], api_visibility="private")
    return demo


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    verify_assets()
    log.info("loading models")
    pipeline.warm()
    log.info("ready (classifier %s, rewriter %s)", pipeline.CLASSIFIER_DIR, pipeline.T5_DIR)
    # One conversion at a time: the models are shared (rodent/service.py).
    build().queue(default_concurrency_limit=1, max_size=32).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        show_error=True,
    )


if __name__ == "__main__":
    main()
