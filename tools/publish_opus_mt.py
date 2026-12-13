# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "ctranslate2>=4.6",
#     "transformers>=4.46,<5",
#     "torch",
#     "sentencepiece",
#     "sacremoses",
#     "huggingface_hub",
# ]
# ///
"""Converts Helsinki-NLP's Opus-MT models for CTranslate2 and publishes them.

livecap downloads Opus-MT models already converted, from a Hugging Face repo
this script fills. Only the maintainer runs it; the app never needs Python.

    uv run tools/publish_opus_mt.py convert [--only en-fr,fr-en] [--jobs 2]
    uv run tools/publish_opus_mt.py upload <owner>/livecap-opus-mt-ct2

`convert` is resumable: it skips models already in the output folder, so it can
be stopped and started again. `upload` writes catalog.json (the list the app
reads, with each file's size and SHA-256) and README.md, then uploads the whole
folder. The models are CC-BY 4.0; README.md credits them.

Which pairs:
- English to every single language Helsinki-NLP publishes.
- Into English from the 25 languages Parakeet (livecap's speech model) hears.
Some models write several languages or scripts and need a token naming the one
to write, such as ">>por<<". Those are kept only when TARGET_TOKENS (a copy of
the table in src/translate/opus_mt.rs) names the token; group models such as
en-gmq are not.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, scan_cache_dir

OUT = Path(__file__).resolve().parent.parent / "target" / "opus-mt-ct2"
FILES = ["model.bin", "config.json", "shared_vocabulary.json", "source.spm", "target.spm"]
PREFIXES = {"opus-mt-tc-big": "big", "opus-mt": "base"}

# The languages Parakeet TDT 0.6B v3 transcribes.
PARAKEET = set(
    "bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split()
)

# ISO 639-5 language groups and other multi-language codes Helsinki-NLP uses.
GROUPS = set(
    """aav afa alv art bat bnt cau ccs cel cpf cpp cus dra esx euq fiu gem gmq gmw
    grk iir inc ine ira itc map mkh mul nic phi poz pqe pqw roa sal sem sit sla tai
    trk tut urj zhx zle zls zlw ber nah sh""".split()
)
# A Bible-only Japanese model under a code that is not Japanese's.
ODD = {"jap"}
# Keep in step with TARGET_TOKENS in src/translate/opus_mt.rs.
TARGET_TOKENS = {
    "ar": ">>ara<<", "bg": ">>bul<<", "et": ">>est<<", "lv": ">>lav<<",
    "pt": ">>por<<", "ro": ">>ron<<", "vi": ">>vie<<", "zh": ">>cmn_Hans<<",
}


def single(code: str) -> bool:
    return re.fullmatch(r"[a-z]{2,3}", code) is not None and code not in GROUPS | ODD


def wanted() -> list[tuple[str, str, str]]:
    """(size, from, to) for every pair to publish."""
    pairs = []
    for m in HfApi().list_models(author="Helsinki-NLP", search="opus-mt"):
        name = m.id.split("/", 1)[1]
        for prefix, size in PREFIXES.items():
            rest = name.removeprefix(prefix + "-")
            if rest == name:
                continue
            parts = rest.split("-")
            if len(parts) != 2:
                break  # A longer name, such as an opus-mt-tc-bible model.
            a, b = parts
            if (a == "en" and single(b)) or (b == "en" and a in PARAKEET):
                pairs.append((size, a, b))
            break
    return sorted(set(pairs))


def folder(size: str, a: str, b: str) -> str:
    prefix = next(p for p, s in PREFIXES.items() if s == size)
    return f"{prefix}-{a}-{b}"


def steerable(vocab: Path, to: str) -> bool:
    """Whether livecap can make the model write `to`: it either writes only
    one language, or has the token TARGET_TOKENS names for `to`."""
    tokens = json.loads(vocab.read_text())
    if not any(re.fullmatch(r">>\w+<<", t) for t in tokens):
        return True
    return TARGET_TOKENS.get(to) in tokens


def convert_one(size: str, a: str, b: str) -> str:
    import ctranslate2

    name = folder(size, a, b)
    dest = OUT / name
    if all((dest / f).is_file() for f in FILES):
        return f"have {name}"
    skipped = OUT / ".skipped" / name
    if skipped.exists():
        return f"skip {name} (writes several languages, and TARGET_TOKENS names none)"
    staging = OUT / ".staging" / name
    shutil.rmtree(staging, ignore_errors=True)
    staging.parent.mkdir(parents=True, exist_ok=True)
    repo = f"Helsinki-NLP/{name}"
    try:
        ctranslate2.converters.TransformersConverter(repo, copy_files=["source.spm", "target.spm"]).convert(
            str(staging), quantization="int8", force=True
        )
        if not steerable(staging / "shared_vocabulary.json", b):
            skipped.parent.mkdir(parents=True, exist_ok=True)
            skipped.touch()
            return f"skip {name} (writes several languages, and TARGET_TOKENS names none)"
        for extra in set(p.name for p in staging.iterdir()) - set(FILES):
            (staging / extra).unlink()
        missing = [f for f in FILES if not (staging / f).is_file()]
        if missing:
            return f"FAIL {name}: missing {missing}"
        shutil.rmtree(dest, ignore_errors=True)
        staging.rename(dest)
        return f"made {name}"
    except Exception as e:  # One bad model should not stop the rest.
        return f"FAIL {name}: {type(e).__name__}: {e}"
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        drop_from_cache(repo)


def drop_from_cache(repo: str) -> None:
    """Deletes the downloaded PyTorch weights, which are 3-4x the converted size."""
    try:
        cache = scan_cache_dir()
        hashes = [r.commit_hash for c in cache.repos if c.repo_id == repo for r in c.revisions]
        if hashes:
            cache.delete_revisions(*hashes).execute()
    except Exception:
        pass


def convert(args) -> None:
    pairs = wanted()
    if args.only:
        only = set(args.only.split(","))
        pairs = [p for p in pairs if f"{p[1]}-{p[2]}" in only]
    print(f"{len(pairs)} models to check", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # Processes, not threads: PyTorch's model loading sets process-wide state
    # (the "meta" default device), so conversions in threads break each other.
    with cf.ProcessPoolExecutor(args.jobs) as pool:
        for i, line in enumerate(pool.map(convert_one, *zip(*pairs)), 1):
            print(f"[{i}/{len(pairs)}] {line}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def catalog() -> dict:
    models = []
    for dest in sorted(p for p in OUT.iterdir() if p.is_dir() and not p.name.startswith(".")):
        prefix, a, b = dest.name.rsplit("-", 2)
        models.append(
            {
                "size": PREFIXES[prefix],
                "from": a,
                "to": b,
                "files": [{"name": f, "bytes": (dest / f).stat().st_size, "sha256": sha256(dest / f)} for f in FILES],
            }
        )
    return {"format": 1, "models": models}


README = """---
license: cc-by-4.0
tags: [translation, ctranslate2, opus-mt, livecap]
---

# Opus-MT for CTranslate2

[Helsinki-NLP's Opus-MT](https://huggingface.co/Helsinki-NLP) translation
models, converted to int8 for [CTranslate2](https://github.com/OpenNMT/CTranslate2)
by [livecap](https://github.com/ProfDoof/livecap), which downloads them from here.

Each folder is one model, named like its source: `opus-mt-en-fr` is converted
from `Helsinki-NLP/opus-mt-en-fr`, and `opus-mt-tc-big-en-fr` from
`Helsinki-NLP/opus-mt-tc-big-en-fr`. `catalog.json` lists every file with its
size and SHA-256.

The models are by the Language Technology Research Group at the University of
Helsinki and are licensed under CC-BY 4.0, as are these conversions. Converted
with `ctranslate2.converters.TransformersConverter` (int8); nothing else is
changed. See each source model's card for its training data and scores.

{count} models.
"""


def upload(args) -> None:
    cat = catalog()
    (OUT / "catalog.json").write_text(json.dumps(cat, indent=1) + "\n")
    (OUT / "README.md").write_text(README.replace("{count}", str(len(cat["models"]))))
    api = HfApi()
    api.create_repo(args.repo, repo_type="model", exist_ok=True)
    api.upload_large_folder(
        repo_id=args.repo, repo_type="model", folder_path=OUT, ignore_patterns=[".skipped/**", ".staging/**"]
    )
    print(f"uploaded {len(cat['models'])} models to https://huggingface.co/{args.repo}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("convert", help="convert every wanted model not yet converted")
    c.add_argument("--only", help="comma-separated pairs, such as en-fr,fr-en")
    c.add_argument("--jobs", type=int, default=2, help="models converted at once")
    c.set_defaults(run=convert)
    u = sub.add_parser("upload", help="write catalog.json and upload everything")
    u.add_argument("repo", help="such as yourname/livecap-opus-mt-ct2")
    u.set_defaults(run=upload)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
