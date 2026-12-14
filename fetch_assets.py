"""Download everything the service needs, and check every file's SHA-256.

    python fetch_assets.py [--dest assets] [--skip-model] [--upstream-classifier]

<dest>/space/  files from the upstream Prompt Squirrel RAG Space
               (FoodDesert/Prompt_Squirrel_RAG, Apache-2.0), pinned to the
               commit below: the retrieval tables, FastText and TF-IDF models,
               tag lists and definitions, and the published T5 rewriter.
<dest>/model/  the prompt-rodent tag classifier with its calibrated thresholds,
               the e621 era table (rodent/era.py), and in retrieval/ the
               retrieval tables rebuilt from NoobAI-XL's e621 snapshot. CC BY-NC-SA 4.0: see the
               model card.

Point the service at them with RODENT_ASSET_DIR=<dest>/space (the classifier
is found at <dest>/model next to it). A file already present with the right
hash is skipped, so a broken download can just be run again. Set HF_TOKEN to
download with your Hugging Face account (higher rate limits); it is optional.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

SPACE = "FoodDesert/Prompt_Squirrel_RAG"
SPACE_REVISION = "8a58b5e691632f935009848810f9ab8268d32866"  # 2026-05-22
MODEL_REPO = os.environ.get("RODENT_MODEL_REPO", "ubi39lo/prompt-rodent")
MODEL_REVISION = os.environ.get("RODENT_MODEL_REVISION", "ea0442777eebaea6e1f914f620896d37fcdd9bf5")
CHUNK = 1 << 20

SPACE_FILES = {
    "e621FastTextModel010Replacement_small.bin": "a9ade94b75665a92776b73d4bb8871deca566b1b24a0866c0b1d2c56fa7ce68e",
    "fluffyrock_3m.csv": "962a181f019567c0641a9fc1a03c865a168d5bc8cfafaf0e6f0cb04415aa81ec",
    "tag_implications-2023-07-20.csv": "688c9d14a0ad6237c8b3088442ed4744a25b2ec9ad94275df027b30d34e343f7",
    "tf_idf_files_420.joblib": "ab3d2a7d71a6ca70cb7012885e6102bd13530872726320ba6798365089f16b3e",
    "word_rating_probabilities.csv": "9e802cfe44f9219f73b89a834e221e9ffeff05e183ffb8e6cbaed7c604981ddf",
    "data/category_registry.csv": "021bd40d061150cd9ac61adc897687b94e51a6a18e121623e5fbd268632a0668",
    "data/corporate_excluded_tags.csv": "d0ba772983f8d423e02c6704a73fd14200eb387482b1fce98486f644670b334b",
    "data/per_group_weight_tuning_caption_evident_n30.csv": "3a4d7d2f4b95791830687619df8265f6162ba73ae536754dafcb6abb04a89f7f",
    "data/probe_tag_definitions.csv": "23f6ad49eb60da741d385d14766ef3d6d8167d054e963e01d29c7402f8039de4",
    "data/probe_tag_definitions_anchor_species_trial.csv": "23f6ad49eb60da741d385d14766ef3d6d8167d054e963e01d29c7402f8039de4",
    "data/probe_tag_definitions_species_strict.csv": "bb5942f2ffaaa3bd8de8d40db96b397a8b6d598945ac678c2eca527ae0faee38",
    "data/simplified_probe_tags.csv": "a192d351f9462a8855ab0b0a101900ae64909c6d3ba4b468034324e25545262c",
    "data/simplified_probe_tags_anchor_species_trial.csv": "6c193ddac8617667e04797c821426273fb51bcb94fc423bff222e4be32e72f40",
    "data/simplified_probe_tags_no_species.csv": "1b75f57cdcf0dd6faab5a7dae5af7dfc13e6d6469f872582369411debdbf2268",
    "data/simplified_probe_tags_with_bear.csv": "429fd58f89d50589689c5e55190a8ce50f568d48ec2d9bf38b7e54f4fce4a986",
    "data/structural_tag_definitions.csv": "387f09857d6b4e523a960cace1c3f198897d263c1a03055906e3258c916a6fae",
    "data/tag_tooltip_overrides.csv": "fcc9be6450ef4895ef3e7d3212770391a769aefec8fd6abaf4cf40d0b6dcba88",
    "data/tag_groups.json": "407b51313a3c6a1c8179993d8cc2541fb374b9a8788b03ee23b83ce374f2c34b",
    "data/tag_wiki_defs.json": "7318936237332c194835bfaeadbb01c154847dcc3f58bd6bc3826166a709619e",
    "models/finetune/t5-rewrite-n30best-20260508/checkpoint-18000/added_tokens.json": "e5dbed56da19e70eb766a51b841e788eccade864d03a40e58219fad7bfe2d2e1",
    "models/finetune/t5-rewrite-n30best-20260508/checkpoint-18000/config.json": "9168af05e73857f7138d6c0638da6c1f81ab698ab8caf30a599529bc3794cdf8",
    "models/finetune/t5-rewrite-n30best-20260508/checkpoint-18000/generation_config.json": "f201c546d9875c5bf8919e2df87f9a3061c86c32f308aecbed5589ad16e6aa30",
    "models/finetune/t5-rewrite-n30best-20260508/checkpoint-18000/model.safetensors": "99619075e8c5c51f7283273b3d883bded0d74b5b1e842269b5148b8332e96844",
    "models/finetune/t5-rewrite-n30best-20260508/checkpoint-18000/special_tokens_map.json": "65d84a9271d68f1230ab99518c00f0f7eaef95c7b363001595ba6fa662d434b1",
    "models/finetune/t5-rewrite-n30best-20260508/checkpoint-18000/spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "models/finetune/t5-rewrite-n30best-20260508/checkpoint-18000/tokenizer_config.json": "0eb57a2ef917ac82432a70d51f08be22d0a4cda2e1fad2321fddf54b39378c12",
}

MODEL_FILES = {
    "classifier_precision_thresholds_calibrated.csv": "44f33d2311d31066135977b78f9988acb30f178a96bc1ef1ae636343c4a1230c",
    "config.json": "f24d2ed426b241236f6d35ce12f7ee68b5c37e1df9d3b7e42517223f2c8bc57a",
    "labels.json": "40bc7cc6b7660cbdd473e6b5e6b08a2cd949ae7032cf6fc57e4271156050b270",
    "model.safetensors": "63e16d4c063b0ab00c874bf61314c7e88c656844ba587c25866a2fc159a29fc3",
    "tokenizer.json": "f8afc5290f89a6ac61c759d214835ee2a89a8a5b221cd4078aabbe28027517c3",
    "tokenizer_config.json": "1bc5855d35399f11026d80e746684128c8c39895f06390fae450732d89951adc",
    "e621_era.json.gz": "eb125317db66678707481bbe5224cac4724878de6643584ebd45744f536705d1",
}

# Prompt Squirrel RAG's own classifier, which training starts from
# (--upstream-classifier). The service doesn't need it.
UPSTREAM_CLASSIFIER = "models/finetune/tag-classifier-modernbert-full"
UPSTREAM_CLASSIFIER_FILES = {
    "classifier_precision_thresholds_calibrated.csv": "5fe72bbdca75653566caaf84c011a68f53145e8f6678afd0fba3e4af0c00bf93",
    "config.json": "13abab972bff5b2a1b7db9c39109119d4b6cf3ebd29f2d3adbf235ad5a170b9c",
    "labels.json": "1a653087d916c500ddd47bfe595873475ef4ce88f4772490530b5309af31dba2",
    "model.safetensors": "9f120a4119c4805ff55ecafe08f1b5b5683b0aebbd7a6809fabc41bcd6f0fec0",
    "special_tokens_map.json": "e386620cb5e9f6570fe98481fde86167b4236cdebdcc42308652574122561619",
    "tokenizer.json": "f8afc5290f89a6ac61c759d214835ee2a89a8a5b221cd4078aabbe28027517c3",
    "tokenizer_config.json": "e7cb600a544347011cd31309043438c57b4fe30d53bbd18d1ad337a044a02bd3",
}


# The retrieval tables rebuilt from NoobAI-XL's e621 snapshot
# (training/build_retrieval.py), in the model repo under retrieval/.
RETRIEVAL_FILES = {
    "tags.csv": "daf0ade71c0f5bc91b2df21b377bd630cc8d30ae0f59677ab5f8d6aaa29604c0",
    "implications.csv": "b8465a6241f452e55422119a592336e7b6093e6d503ad3dfb8d6f5b678d611d7",
    "tfidf.joblib": "77b2e53fbde08ea4e419dcaa5265ef54659e66d123d929af9775445ee27aec0a",
    "fasttext.bin": "930d09989e04b9bd83391fea334444dd7c392340526b133019386312e49b1c8d",
    "build.json": "83adee040432b856a2d51b577f1fac6be4e70f29ca61bf7445df1679cabd3806",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, expected: str) -> None:
    if dest.is_file() and sha256(dest) == expected:
        print(f"ok       {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    headers = {"User-Agent": "prompt-rodent-fetch"}
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    print(f"download {dest}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r, part.open("wb") as f:
        for block in iter(lambda: r.read(CHUNK), b""):
            f.write(block)
    got = sha256(part)
    if got != expected:
        part.unlink()
        raise SystemExit(f"hash mismatch for {dest}: expected {expected}, got {got}")
    part.replace(dest)


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="assets")
    ap.add_argument("--skip-model", action="store_true", help="only the Space's files")
    ap.add_argument("--upstream-classifier", action="store_true",
                    help="also Prompt Squirrel RAG's classifier, the starting point for training")
    args = ap.parse_args(argv[1:])
    dest = Path(args.dest)
    for path, digest in SPACE_FILES.items():
        fetch(f"https://huggingface.co/spaces/{SPACE}/resolve/{SPACE_REVISION}/{path}", dest / "space" / path, digest)
    if args.upstream_classifier:
        for name, digest in UPSTREAM_CLASSIFIER_FILES.items():
            path = f"{UPSTREAM_CLASSIFIER}/{name}"
            fetch(f"https://huggingface.co/spaces/{SPACE}/resolve/{SPACE_REVISION}/{path}", dest / "space" / path, digest)
    if not args.skip_model:
        for path, digest in MODEL_FILES.items():
            fetch(f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{path}", dest / "model" / path, digest)
        for name, digest in RETRIEVAL_FILES.items():
            fetch(f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/retrieval/{name}",
                  dest / "model" / "retrieval" / name, digest)
    print("all files present and verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
