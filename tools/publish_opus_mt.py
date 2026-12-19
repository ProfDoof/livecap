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
#
# # On Linux (the Actions job), PyTorch without CUDA, which would add gigabytes.
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Converts Helsinki-NLP's Opus-MT models for CTranslate2 and publishes them.

livecap downloads Opus-MT models already converted, from a Hugging Face repo
this script fills. Only the maintainer runs it; the app never needs Python.

    uv run tools/publish_opus_mt.py check <owner>/livecap-opus-mt-ct2
    uv run tools/publish_opus_mt.py convert [--changed <repo>] [--only en-fr,fr-en] [--jobs 2]
    uv run tools/publish_opus_mt.py upload <owner>/livecap-opus-mt-ct2

`check` changes nothing: it lists the models that are new or changed since
they were published. A model has changed when a file its conversion reads
(config, vocabularies, weights) has, not when only its model card has.
catalog.json records the Helsinki-NLP commit each model was converted from;
for a model published before that, the file dates are compared instead.

`convert` converts every wanted model, or with --changed only those `check`
lists, each at the commit it checked. It is resumable: it skips models already
in the output folder at that commit, so it can be stopped and started again.

`upload` merges the output folder into the published catalog.json (the list
the app reads, with each file's size and SHA-256, and each model's source
commit), writes README.md, and uploads them with the converted models. Models
not in the output folder stay as published. The models are CC-BY 4.0;
README.md credits them.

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
import os
import re
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, scan_cache_dir
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError, RevisionNotFoundError

OUT = Path(__file__).resolve().parent.parent / "target" / "opus-mt-ct2"
# convert's exit status when some models failed and the rest were converted.
FAILED_CONVERSIONS = 3
FILES = ["model.bin", "config.json", "shared_vocabulary.json", "source.spm", "target.spm"]
# The files of a Helsinki-NLP repo that a conversion reads; a change to any
# other (the model card, TensorFlow weights) leaves the conversion as it was.
SOURCE_FILES = {
    "config.json", "generation_config.json", "source.spm", "target.spm", "vocab.json",
    "tokenizer_config.json", "special_tokens_map.json", "pytorch_model.bin", "model.safetensors",
}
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


def patiently(call, *args, **kwargs):
    """Calls the Hub, waiting and asking again while it answers 429 Too Many
    Requests: checking every model takes hundreds of requests, more than the
    Hub allows a runner's IP address at once without a token."""
    for wait in (30, 60, 120, 240, 300, 300, None):
        try:
            return call(*args, **kwargs)
        except HfHubHTTPError as e:
            response = getattr(e, "response", None)
            if wait is None or response is None or response.status_code != 429:
                raise
            after = response.headers.get("Retry-After", "")
            wait = max(wait, int(after)) if after.isdigit() else wait
            print(f"The Hub is rate limiting; trying again in {wait} s", file=sys.stderr, flush=True)
            time.sleep(wait)


class Hub:
    """HfApi, with every call made patiently."""

    def __init__(self):
        self.api = HfApi()

    def __getattr__(self, name):
        call = getattr(self.api, name)
        # Some calls page through their results lazily: read them all inside
        # the retry, so a 429 on a later page is retried too.
        return lambda *args, **kwargs: patiently(lambda: list(call(*args, **kwargs)))


def single(code: str) -> bool:
    return re.fullmatch(r"[a-z]{2,3}", code) is not None and code not in GROUPS | ODD


def wanted() -> dict[tuple[str, str, str], str]:
    """(size, from, to) for every pair to publish, with its repo's latest commit."""
    pairs = {}
    for m in Hub().list_models(author="Helsinki-NLP", search="opus-mt", expand=["sha"]):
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
                pairs[(size, a, b)] = m.sha
            break
    return dict(sorted(pairs.items()))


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


def read_marker(path: Path) -> str | None:
    """The commit in a .sources or .skipped marker, or None if there is none."""
    try:
        return path.read_text().strip() or None
    except FileNotFoundError:
        return None


def convert_one(size: str, a: str, b: str, sha: str) -> str:
    """Converts one model at commit `sha`, recording the commit in .sources
    (or in .skipped, for a model livecap cannot steer)."""
    import ctranslate2

    name = folder(size, a, b)
    dest = OUT / name
    source = OUT / ".sources" / name
    if all((dest / f).is_file() for f in FILES) and read_marker(source) == sha:
        return f"have {name}"
    skipped = OUT / ".skipped" / name
    if skipped.exists() and read_marker(skipped) in (sha, None):
        return f"skip {name} (writes several languages, and TARGET_TOKENS names none)"
    staging = OUT / ".staging" / name
    shutil.rmtree(staging, ignore_errors=True)
    staging.parent.mkdir(parents=True, exist_ok=True)
    repo = f"Helsinki-NLP/{name}"
    try:
        # Downloading the checkpoint can be rate limited too (429), and the
        # error reaches here wrapped by transformers, so only its text says so.
        for wait in (60, 120, 240, 300, None):
            try:
                ctranslate2.converters.TransformersConverter(
                    repo, copy_files=["source.spm", "target.spm"], revision=sha
                ).convert(str(staging), quantization="int8", force=True)
                break
            except Exception as e:
                if wait is None or "429" not in str(e):
                    raise
                print(f"{name}: the Hub is rate limiting; trying again in {wait} s", file=sys.stderr, flush=True)
                time.sleep(wait)
        if not steerable(staging / "shared_vocabulary.json", b):
            skipped.parent.mkdir(parents=True, exist_ok=True)
            skipped.write_text(sha + "\n")
            return f"skip {name} (writes several languages, and TARGET_TOKENS names none)"
        for extra in set(p.name for p in staging.iterdir()) - set(FILES):
            (staging / extra).unlink()
        # The converter writes JSON with the system's line endings; LF makes a
        # conversion on Windows the same, byte for byte, as on Linux or macOS.
        for json_file in ("config.json", "shared_vocabulary.json"):
            path = staging / json_file
            if path.is_file():
                path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        missing = [f for f in FILES if not (staging / f).is_file()]
        if missing:
            return f"FAIL {name}: missing {missing}"
        shutil.rmtree(dest, ignore_errors=True)
        staging.rename(dest)
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(sha + "\n")
        skipped.unlink(missing_ok=True)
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


def published(repo: str) -> dict:
    """The repo's catalog.json, or an empty one before the first upload."""
    try:
        path = patiently(hf_hub_download, repo, "catalog.json", repo_type="model")
    except (EntryNotFoundError, RepositoryNotFoundError):
        return {"format": 1, "models": []}
    return json.loads(Path(path).read_text())


def source_files(api: Hub, repo: str, revision: str) -> dict[str, str]:
    """The blob ID of each file a conversion reads, at `revision`."""
    files = [f for f in api.list_repo_files(repo, revision=revision) if f in SOURCE_FILES]
    if not files:
        return {}
    return {f.path: f.blob_id for f in api.get_paths_info(repo, files, revision=revision)}


def plan(repo: str) -> list[tuple[str, tuple[str, str, str], str, str]]:
    """What has changed since the models were published, as
    (what, pair, latest commit, why), what being one of:

    - "new": wanted, but neither published nor known to be unsteerable;
    - "changed": a file the conversion reads differs from the one converted;
    - "record": converted from the files at the latest commit, which the
      catalog does not yet record (it predates recording, or only other files
      changed since);
    - "same": the catalog records the latest commit.
    """
    api = Hub()
    cat = published(repo)
    models = {folder(m["size"], m["from"], m["to"]): m for m in cat["models"]}
    skipped = {s["name"]: s.get("source") for s in cat.get("skipped", [])}
    # When each published model was last uploaded, for models with no source
    # commit recorded.
    unrecorded = [name for name, m in models.items() if not m.get("source")]
    uploaded = {}
    for start in range(0, len(unrecorded), 50):
        paths = [f"{name}/model.bin" for name in unrecorded[start : start + 50]]
        for info in api.get_paths_info(repo, paths, expand=True):
            uploaded[info.path.split("/")[0]] = info.last_commit.date
    steps = []
    for pair, sha in wanted().items():
        name = folder(*pair)
        entry = models.get(name)
        if name in skipped and skipped[name] == sha:
            continue
        if entry is None:
            if name in skipped:
                steps.append(("changed", pair, sha, "skipped before; it may now be steerable"))
            else:
                steps.append(("new", pair, sha, "not published"))
        elif entry.get("source") == sha:
            steps.append(("same", pair, sha, ""))
        elif entry.get("source"):
            try:
                old = source_files(api, f"Helsinki-NLP/{name}", entry["source"])
            except RevisionNotFoundError:  # History rewritten upstream.
                steps.append(("changed", pair, sha, f"{entry['source'][:8]} is no longer in its history"))
                continue
            new = source_files(api, f"Helsinki-NLP/{name}", sha)
            differ = sorted(f for f in old.keys() | new.keys() if old.get(f) != new.get(f))
            if differ:
                steps.append(("changed", pair, sha, f"{', '.join(differ)} since {entry['source'][:8]}"))
            else:
                steps.append(("record", pair, sha, f"only other files changed since {entry['source'][:8]}"))
        else:
            infos = api.get_paths_info(
                f"Helsinki-NLP/{name}",
                [f for f in api.list_repo_files(f"Helsinki-NLP/{name}", revision=sha) if f in SOURCE_FILES],
                revision=sha,
                expand=True,
            )
            # No upload date (its model.bin is not on the Hub): convert it again.
            at = uploaded.get(name)
            later = sorted(i.path for i in infos if at is None or i.last_commit.date > at)
            if later:
                steps.append(("changed", pair, sha, f"{', '.join(later)} changed after it was converted"))
            else:
                steps.append(("record", pair, sha, "converted from these files; no commit recorded"))
    return steps


def check(args) -> None:
    report(plan(args.repo))


def report(steps) -> None:
    """Prints what plan() found, and on GitHub Actions puts it on the run's page."""
    counts = {}
    lines = []
    for what, pair, sha, why in steps:
        counts[what] = counts.get(what, 0) + 1
        if what != "same":
            lines.append(f"{what:8} {folder(*pair):32} {sha[:8]}  {why}")
    summary = ", ".join(f"{n} {what}" for what, n in sorted(counts.items()))
    print("\n".join(lines + [f"{len(steps)} models: {summary}"]))
    # On GitHub Actions, the same list on the run's page.
    if out := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(out, "a") as f:
            f.write(f"### Opus-MT models\n\n{len(steps)} models: {summary}\n\n")
            if lines:
                f.write("```\n" + "\n".join(lines) + "\n```\n")


def convert(args) -> int | None:
    if args.changed:
        steps = plan(args.changed)
        # Shown here too, so a run that converts need not ask the Hub twice.
        report(steps)
        pairs = {pair: sha for what, pair, sha, _ in steps if what in ("new", "changed")}
        # Commits to record without converting.
        for what, pair, sha, _ in steps:
            if what == "record":
                marker = OUT / ".sources" / folder(*pair)
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(sha + "\n")
    else:
        pairs = wanted()
    if args.only:
        only = set(args.only.split(","))
        pairs = {p: sha for p, sha in pairs.items() if f"{p[1]}-{p[2]}" in only}
    print(f"{len(pairs)} models to check", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if not pairs:
        return
    sizes, froms, tos = zip(*pairs)
    # Processes, not threads: PyTorch's model loading sets process-wide state
    # (the "meta" default device), so conversions in threads break each other.
    failed = []
    with cf.ProcessPoolExecutor(args.jobs) as pool:
        for i, line in enumerate(pool.map(convert_one, sizes, froms, tos, pairs.values()), 1):
            print(f"[{i}/{len(pairs)}] {line}", flush=True)
            if line.startswith("FAIL"):
                failed.append(line)
    if failed:
        # The models that did convert are kept, to be uploaded; the run still
        # fails, so nobody takes it for complete.
        print(f"{len(failed)} of {len(pairs)} models failed to convert", file=sys.stderr)
        if out := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(out, "a") as f:
                f.write(f"### {len(failed)} failed to convert\n\n```\n" + "\n".join(failed) + "\n```\n")
        return FAILED_CONVERSIONS


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def catalog(old: dict) -> dict:
    """`old`, the published catalog, with the output folder's models and
    commits merged in. The app reads only format, models and their files."""
    models = {folder(m["size"], m["from"], m["to"]): m for m in old["models"]}
    for dest in sorted(p for p in OUT.iterdir() if p.is_dir() and not p.name.startswith(".")):
        prefix, a, b = dest.name.rsplit("-", 2)
        models[dest.name] = {
            "size": PREFIXES[prefix],
            "from": a,
            "to": b,
            "files": [{"name": f, "bytes": (dest / f).stat().st_size, "sha256": sha256(dest / f)} for f in FILES],
        }
    for name, entry in models.items():
        if sha := read_marker(OUT / ".sources" / name):
            entry["source"] = sha
    skipped = {s["name"]: s for s in old.get("skipped", [])}
    for marker in (OUT / ".skipped").glob("*"):
        skipped[marker.name] = {"name": marker.name, "source": read_marker(marker)}
    for name in models:
        skipped.pop(name, None)
    return {
        "format": 1,
        "models": [models[k] for k in sorted(models)],
        "skipped": [skipped[k] for k in sorted(skipped)],
    }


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
    cat = catalog(published(args.repo))
    (OUT / "catalog.json").write_text(json.dumps(cat, indent=1) + "\n")
    (OUT / "README.md").write_text(README.replace("{count}", str(len(cat["models"]))))
    api = HfApi()
    api.create_repo(args.repo, repo_type="model", exist_ok=True)
    # The models first, in as many commits as upload_large_folder likes, then
    # catalog.json in a commit of its own. The app reads the catalog at one
    # commit and takes every file from that same commit, so a commit whose
    # catalog lists a model must already hold its files.
    api.upload_large_folder(
        repo_id=args.repo,
        repo_type="model",
        folder_path=OUT,
        ignore_patterns=[".skipped/**", ".staging/**", ".sources/**", "catalog.json", "README.md"],
    )
    api.upload_folder(
        repo_id=args.repo,
        repo_type="model",
        folder_path=OUT,
        allow_patterns=["catalog.json", "README.md"],
        commit_message="Update catalog.json",
    )
    print(f"uploaded {len(cat['models'])} models to https://huggingface.co/{args.repo}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    k = sub.add_parser("check", help="list the models new or changed since they were published")
    k.add_argument("repo", help="such as yourname/livecap-opus-mt-ct2")
    k.set_defaults(run=check)
    c = sub.add_parser("convert", help="convert every wanted model not yet converted")
    c.add_argument("--changed", metavar="REPO", help="only the models new or changed since published to REPO")
    c.add_argument("--only", help="comma-separated pairs, such as en-fr,fr-en")
    c.add_argument("--jobs", type=int, default=2, help="models converted at once")
    c.set_defaults(run=convert)
    u = sub.add_parser("upload", help="merge into catalog.json and upload the output folder")
    u.add_argument("repo", help="such as yourname/livecap-opus-mt-ct2")
    u.set_defaults(run=upload)
    args = p.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
