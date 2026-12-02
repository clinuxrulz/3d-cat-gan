#!/usr/bin/env python3
"""Merge the Poly/clean catalog with the curated Objaverse catalog.

`fetch_models.py` writes separate catalogs per source. This script applies the
hand-curated exclusions (dogs, avatars, props, scenes, humanoids, broken
entries), removes models that appear in both the clean and full Objaverse sets
by comparing their Sketchfab hashes, and writes one ``prepare_data.py``-ready
catalog plus an attribution file.

    python training/merge_catalogs.py
    python training/prepare_data.py \\
        --models training/cat_models_merged.json \\
        --glb-dir .scratch/cats_merged \\
        --out data/cats64_merged.npz
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Objaverse titles that are dogs, avatars, props, scenes, humanoids or broken.
# This list was built from the actual thumbnails, not just the names.
OBJAVERSE_EXCLUDE = [
    r"^Kathy_test1$",
    r"^Amy cat Name Tag$",
    r"^Angela (dancing|running)$",
    r"^ATTACK DOGE$",
    r"^Benjamin$",
    r"^Bob$",
    r"^Bob the Cat$",
    r"^Cat Suit$",
    r"^Chien_Olivia$",
    r"^Desktop$",
    r"^FinalProject_AntoinetteV$",
    r"^Fly Cat$",
    r"^Hello Kitty$",
    r"^Hello Kitty Stuffie$",
    r"^Husky puppy$",
    r"^Litten \(No Texture\)$",
    r"^Mae$",
    r"^Mew 1\.0$",
    r"^MonsterMash Cat Mon$",
    r"^Photo Scan: Wood Cat$",
    r"^Plush Animal STEM Kit$",
    r"^商資",
    r"^Tom -The Tom and Jerry Show$",
    r"^Vaska$",
    r"^【VRC",
    r"^Wii - PokePark",
]
OBJAVERSE_RE = re.compile("|".join(OBJAVERSE_EXCLUDE), re.IGNORECASE)

# Extra entries that are scenes rather than one clean cat.
EXTRA_EXCLUDE = re.compile(r"^(Staircase with Cat|Bowls Cat)$", re.IGNORECASE)

HASH_RE = re.compile(r"([0-9a-f]{8})(?:[0-9a-f]{24})?(?:\.glb)?$", re.IGNORECASE)


def normalise(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def model_hash(entry: dict) -> str | None:
    """Return the first eight hex characters of a Sketchfab/Objaverse id."""
    identifier = entry.get("id") or ""
    if identifier.startswith("objaverse-"):
        value = identifier.removeprefix("objaverse-")
        return value[:8].lower()
    if entry.get("source") == "clean":
        match = re.search(r"-([0-9a-f]{8})(?:-\d+)?$", identifier, re.IGNORECASE)
        if match:
            return match.group(1).lower()
    return None


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=Path, default=ROOT / "training" / "cat_models_extra.json")
    parser.add_argument(
        "--objaverse", type=Path, default=ROOT / "training" / "cat_models_objaverse.json"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "training" / "cat_models_merged.json")
    parser.add_argument(
        "--attribution", type=Path, default=ROOT / "training" / "ATTRIBUTION_merged.md"
    )
    args = parser.parse_args()

    selected: list[dict] = []
    for entry in load(args.extra):
        if EXTRA_EXCLUDE.match(entry.get("title") or ""):
            continue
        selected.append(entry)

    removed: list[str] = []
    for entry in load(args.objaverse):
        if OBJAVERSE_RE.search(entry.get("title") or ""):
            removed.append(entry.get("title") or entry.get("id") or "?")
            continue
        selected.append(entry)

    # Prefer the clean copy of a model when both catalogs contain it. The clean
    # GLBs are plain engine exports, while the full Objaverse path can need
    # meshopt decoding that the small GLB reader does not implement.
    selected.sort(key=lambda entry: 0 if entry.get("source") == "clean" else 1)
    seen_hashes: set[str] = set()
    seen_urls: set[str] = set()
    seen_title_author: set[tuple[str, str]] = set()
    merged: list[dict] = []
    for entry in selected:
        hashed = model_hash(entry)
        url = entry.get("glb")
        key = (normalise(entry.get("title")), normalise(entry.get("author")))
        if hashed and hashed in seen_hashes:
            continue
        if url in seen_urls:
            continue
        if key[0] and key[1] and key in seen_title_author:
            continue
        if hashed:
            seen_hashes.add(hashed)
        if url:
            seen_urls.add(url)
        if key[0] and key[1]:
            seen_title_author.add(key)
        merged.append(entry)

    seen_ids: set[str] = set()
    for entry in merged:
        base = entry["id"]
        value = base
        suffix = 2
        while value in seen_ids:
            value = f"{base}-{suffix}"
            suffix += 1
        entry["id"] = value
        seen_ids.add(value)

    args.out.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Merged model attribution",
        "",
        "Generated by `training/merge_catalogs.py` from the Poly/clean catalog",
        "and the curated Objaverse catalog. Keep this with the dataset.",
        "",
    ]
    for entry in merged:
        author = entry.get("author") or "unknown author"
        page = entry.get("page") or entry.get("glb")
        lines.append(
            f"- **{entry['title']}** — {entry.get('license') or 'unknown licence'} — "
            f"{author} — [source]({page})"
        )
    args.attribution.write_text("\n".join(lines) + "\n", encoding="utf-8")

    sources = Counter(entry.get("source") for entry in merged)
    families = Counter(entry.get("family") for entry in merged)
    print(f"merged {len(merged)} models")
    print("sources: " + ", ".join(f"{k} {v}" for k, v in sorted(sources.items())))
    print("families: " + ", ".join(f"{k} {v}" for k, v in sorted(families.items())))
    print(f"removed {len(removed)} Objaverse false positives")
    print(f"wrote {args.out}")
    print(f"wrote {args.attribution}")


if __name__ == "__main__":
    main()
