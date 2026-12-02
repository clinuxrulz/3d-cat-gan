"""Fetch extra cat and feline GLBs from Poly Pizza and Hugging Face.

Sources
-------
poly
    Poly Pizza's public search API. Low-poly, mostly CC0 / CC BY, and the same
    style as the original thirty cats.
clean
    ``codepawl/objaverse-clean-glb``: 6,015 CC0 / CC BY models from Objaverse,
    repacked as plain ``engine/`` GLBs. Filtered to the ``animals-pets`` kind
    and cat-family titles.
objaverse
    ``allenai/objaverse``: use the LVIS annotations to pull the ``cat``,
    ``kitten``, ``lion``, ``tiger`` and ``cougar`` categories, then keep only
    per-object CC BY / CC0 metadata. This is the volume source, but it needs
    about 0.6 GB of metadata shards on a full run.

The output is a ``cat_models.json``-compatible catalog, so it can be fed
straight to ``prepare_data.py``:

    python training/fetch_models.py --source clean poly --include-base
    python training/prepare_data.py \
        --models training/cat_models_extra.json \
        --glb-dir .scratch/cats_extra \
        --out data/cats64_extra.npz

On a phone / Termux the default ``clean poly`` run is light. The ``objaverse``
source is intended for Colab, where its metadata download is cheap.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "3d-cat-gan/1.0 (+https://github.com/big-mesh-studios/3d-cat-gan)"
HF = "https://huggingface.co/datasets"
CLEAN_REPO = "codepawl/objaverse-clean-glb"
OBJAVERSE_REPO = "allenai/objaverse"
POLY_API = "https://poly.pizza/api/search/{query}?Page={page}"

DEFAULT_POLY_QUERIES = [
    "cat",
    "kitten",
    "kitty",
    "feline",
    "pet",
    "pets",
    "lion",
    "tiger",
    "cougar",
    "leopard",
    "cheetah",
    "jaguar",
    "panther",
    "bobcat",
    "lynx",
    "ocelot",
    "puma",
]

DOMESTIC_RE = re.compile(
    r"\b(cat|cats|kitten|kittens|kitty|feline|tabby|sphynx|siamese|persian|"
    r"calico|manx|ragdoll|burmese|abyssinian)\b",
    re.IGNORECASE,
)
BIG_CAT_RE = re.compile(
    r"\b(lion|lions|tiger|tigers|leopard|panther|jaguar|lynx|ocelot|cheetah|"
    r"cougar|puma|bobcat|sabertooth|sabretooth|smilodon)\b",
    re.IGNORECASE,
)

# Reject scenes, accessories, body parts, vehicles and humanoid cat characters.
# The goal is one upright, mostly whole cat per GLB, not every object whose
# name happens to contain "cat".
REJECT_RE = re.compile(
    r"\b("
    r"cat ?girl|catgirl|cat ?ears?|cat ?eyes?|cat ?food|cat ?bed|cat ?tree|"
    r"cat ?tunnel|cat ?beanie|cat ?armor|cat ?goddess|cat ?mask|cat ?statue|"
    r"cat ?lamp|cat ?light|cat ?dispenser|cat ?donut|donut ?cat|kitty ?donut|"
    r"cat ?in a tree|cat ?on a fridge|cat ?with|cat ?in cute|cat ?backpack|"
    r"cat ?pumpkin|halloween cat|night ?light|dispenser|donut|backpack|fridge|"
    r"pumpkin|bike|tree|tunnel|bed|ears?|eyes?|food|toy|mask|armou?r(?:ed)?|"
    r"statue|door ?knocker|fountain|table|carpet|dance|girl|bot|robot|mech|"
    r"racecraft|jet|aircraft|car|vehicle|computer|skull|head|paw|fursuit|dead|"
    r"skeleton|bone|fossil|mummy|taxidermy|base|cats|kittens|sea lion|"
    r"lion ?fish|ring tailed|hunter|warrior|knight|character|xj|x308|sedan|"
    r"banana|strawberr|cybernetic"
    r")\b",
    re.IGNORECASE,
)


def request(url: str, timeout: int) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT})


def fetch_json(url: str, timeout: int, retries: int = 3) -> dict:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request(url, timeout), timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            last_error = error
            if error.code in (429, 500, 502, 503) and attempt + 1 < retries:
                time.sleep(2 ** attempt * 2)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
                continue
    raise RuntimeError(f"failed to fetch {url}: {last_error}")


def download_file(url: str, path: Path, timeout: int, retries: int = 3) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request(url, timeout), timeout=timeout) as response:
                with partial.open("wb") as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
            partial.replace(path)
            return
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as error:
            last_error = error
            if partial.exists():
                partial.unlink()
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
                continue
    raise RuntimeError(f"failed to download {url}: {last_error}")


def hf_url(repo: str, path: str) -> str:
    return f"{HF}/{repo}/resolve/main/{urllib.parse.quote(path, safe='/')}"


def load_gzip_json(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "model"


def family_for(title: str) -> str | None:
    if DOMESTIC_RE.search(title):
        return "domestic"
    if BIG_CAT_RE.search(title):
        return "big_cat"
    return None


def license_ok(license_name: str | None) -> bool:
    if not license_name:
        return False
    value = license_name.strip().lower()
    return value in {"by", "cc0"} or value.startswith("cc0") or value.startswith("cc-by")


def license_label(license_name: str) -> str:
    return {
        "by": "CC-BY-4.0",
        "cc0": "CC0-1.0",
    }.get(license_name.strip().lower(), license_name)


def rejected(title: str) -> bool:
    return bool(REJECT_RE.search(title))


def make_entry(
    *,
    identifier: str,
    title: str,
    license_name: str,
    glb: str,
    page: str | None,
    source: str,
    family: str,
    author: str | None = None,
    triangles: int | None = None,
) -> dict:
    return {
        "id": identifier,
        "title": title.strip() or identifier,
        "license": license_name,
        "glb": glb,
        "page": page or "",
        "source": source,
        "family": family,
        "author": author or "",
        "triangles": int(triangles) if triangles else None,
    }


def poly_candidates(args: argparse.Namespace) -> list[dict]:
    queries = args.poly_queries or DEFAULT_POLY_QUERIES
    seen: dict[str, dict] = {}
    for query in queries:
        print(f"poly: searching {query!r}", flush=True)
        for page in range(args.poly_pages):
            url = POLY_API.format(query=urllib.parse.quote(query), page=page)
            try:
                payload = fetch_json(url, args.timeout, args.retries)
            except Exception as error:  # noqa: BLE001 - keep going through rate limits
                print(f"  page {page}: {error}", flush=True)
                break
            results = payload.get("results") or []
            if not results:
                break
            added = 0
            for result in results:
                title = result.get("title") or ""
                family = family_for(title)
                if family is None or rejected(title):
                    continue
                if family == "big_cat" and not args.include_big_cats:
                    continue
                if not license_ok(result.get("licence")):
                    continue
                preview = result.get("previewUrl") or ""
                glb = re.sub(r"\.(?:webp|jpe?g|png)$", ".glb", preview, flags=re.IGNORECASE)
                if not glb.endswith(".glb"):
                    continue
                public_id = result.get("publicID") or ""
                if not public_id:
                    continue
                entry = make_entry(
                    identifier=f"poly-{safe_id(public_id)}",
                    title=title,
                    license_name=result.get("licence") or "",
                    glb=glb,
                    page=f"https://poly.pizza/m/{public_id}",
                    source="poly",
                    family=family,
                    author=(result.get("creator") or {}).get("username"),
                )
                if entry["glb"] not in seen:
                    seen[entry["glb"]] = entry
                    added += 1
            print(f"  page {page}: +{added} (total {len(seen)})", flush=True)
            if added == 0:
                break
            time.sleep(args.poly_delay)
    return list(seen.values())


def clean_candidates(args: argparse.Namespace) -> list[dict]:
    cache = args.cache_dir / "objaverse-clean"
    metadata = cache / "metadata.jsonl"
    if not metadata.exists():
        print("clean: downloading metadata.jsonl", flush=True)
        download_file(hf_url(CLEAN_REPO, "metadata.jsonl"), metadata, args.timeout, args.retries)

    entries: list[dict] = []
    with metadata.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            title = row.get("title") or ""
            family = family_for(title)
            if family is None or rejected(title):
                continue
            if family == "big_cat" and not args.include_big_cats:
                continue
            if not args.clean_all_kinds and row.get("kind") != "animals-pets":
                continue
            if not license_ok(row.get("license")):
                continue
            triangles = row.get("triangles")
            if triangles and triangles > args.max_faces:
                continue
            relative = (row.get("files") or {}).get("engine")
            if not relative:
                continue
            entries.append(
                make_entry(
                    identifier=f"clean-{safe_id(row.get('id') or title)}",
                    title=title,
                    license_name=row.get("license") or "",
                    glb=hf_url(CLEAN_REPO, relative),
                    page=row.get("source_url"),
                    source="clean",
                    family=family,
                    author=row.get("authors"),
                    triangles=triangles,
                )
            )
    return entries


def objaverse_candidates(args: argparse.Namespace) -> list[dict]:
    cache = args.cache_dir / "objaverse"
    cache.mkdir(parents=True, exist_ok=True)
    lvis_path = cache / "lvis-annotations.json.gz"
    paths_path = cache / "object-paths.json.gz"
    if not lvis_path.exists():
        print("objaverse: downloading lvis-annotations.json.gz", flush=True)
        download_file(hf_url(OBJAVERSE_REPO, "lvis-annotations.json.gz"), lvis_path, args.timeout, args.retries)
    if not paths_path.exists():
        print("objaverse: downloading object-paths.json.gz", flush=True)
        download_file(hf_url(OBJAVERSE_REPO, "object-paths.json.gz"), paths_path, args.timeout, args.retries)

    annotations = load_gzip_json(lvis_path)
    object_paths = load_gzip_json(paths_path)

    families: dict[str, str] = {}
    for uid in annotations.get("cat", []) + annotations.get("kitten", []):
        families.setdefault(uid, "domestic")
    if args.include_big_cats:
        for category in ("lion", "tiger", "cougar"):
            for uid in annotations.get(category, []):
                families.setdefault(uid, "big_cat")

    by_shard: dict[str, list[str]] = defaultdict(list)
    for uid in families:
        relative = object_paths.get(uid)
        if not relative:
            continue
        parts = relative.split("/")
        if len(parts) < 2:
            continue
        by_shard[parts[1]].append(uid)

    shards = sorted(by_shard)
    if args.objaverse_shards > 0:
        shards = shards[: args.objaverse_shards]
    print(
        f"objaverse: {len(families)} annotated felines across {len(by_shard)} shards; "
        f"reading {len(shards)}",
        flush=True,
    )

    def read_shard(shard: str) -> dict:
        path = cache / "metadata" / f"{shard}.json.gz"
        download_file(hf_url(OBJAVERSE_REPO, f"metadata/{shard}.json.gz"), path, args.timeout, args.retries)
        return load_gzip_json(path)

    entries: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.metadata_workers) as executor:
        futures = {executor.submit(read_shard, shard): shard for shard in shards}
        for done, future in enumerate(as_completed(futures), 1):
            shard = futures[future]
            try:
                metadata = future.result()
            except Exception as error:  # noqa: BLE001 - one bad shard is not fatal
                print(f"  {shard}: {error}", flush=True)
                continue
            for uid in by_shard[shard]:
                row = metadata.get(uid) or {}
                title = row.get("name") or ""
                if not title or rejected(title):
                    continue
                if not license_ok(row.get("license")):
                    continue
                faces = row.get("faceCount")
                if faces and faces > args.max_faces:
                    continue
                path = object_paths[uid]
                entries.append(
                    make_entry(
                        identifier=f"objaverse-{safe_id(uid)}",
                        title=title,
                        license_name=license_label(row.get("license") or ""),
                        glb=hf_url(OBJAVERSE_REPO, path),
                        page=row.get("viewerUrl"),
                        source="objaverse",
                        family=families[uid],
                        author=(row.get("user") or {}).get("username"),
                        triangles=faces,
                    )
                )
            if done % 10 == 0 or done == len(shards):
                print(f"  shards {done}/{len(shards)} (cat candidates {len(entries)})", flush=True)
    return entries


def base_candidates() -> list[dict]:
    path = ROOT / "training" / "cat_models.json"
    if not path.exists():
        return []
    entries = []
    for row in json.loads(path.read_text()):
        title = row.get("title") or ""
        entries.append(
            make_entry(
                identifier=row["id"],
                title=title,
                license_name=row.get("license") or "",
                glb=row["glb"],
                page=row.get("page"),
                source="base",
                family=family_for(title) or "domestic",
            )
        )
    return entries


def dedupe(entries: list[dict]) -> list[dict]:
    seen_urls: set[str] = set()
    seen_shapes: set[tuple[str, int | None]] = set()
    output: list[dict] = []
    for entry in entries:
        url_key = entry["glb"]
        shape_key = (entry["title"].strip().lower(), entry.get("triangles"))
        if url_key in seen_urls:
            continue
        if entry.get("triangles") and shape_key in seen_shapes:
            continue
        seen_urls.add(url_key)
        if entry.get("triangles"):
            seen_shapes.add(shape_key)
        output.append(entry)
    return output


def write_catalog(entries: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_attribution(entries: list[dict], path: Path) -> None:
    lines = [
        "# Extra model attribution",
        "",
        "Generated by `training/fetch_models.py`. Merge what you use into",
        "`data/ATTRIBUTION.md` and keep the source links.",
        "",
    ]
    for entry in entries:
        author = entry.get("author") or "unknown author"
        page = entry.get("page") or entry.get("glb")
        lines.append(
            f"- **{entry['title']}** — {entry.get('license') or 'unknown licence'} — "
            f"{author} — [source]({page})"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def download_catalog(entries: list[dict], args: argparse.Namespace) -> tuple[int, int]:
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def one(entry: dict) -> tuple[str, bool]:
        path = args.out_dir / f"{entry['id']}.glb"
        if path.exists() and path.stat().st_size > 0 and not args.overwrite:
            return entry["id"], True
        download_file(entry["glb"], path, args.timeout, args.retries)
        return entry["id"], True

    failed = 0
    with ThreadPoolExecutor(max_workers=args.download_workers) as executor:
        futures = {executor.submit(one, entry): entry for entry in entries}
        for done, future in enumerate(as_completed(futures), 1):
            entry = futures[future]
            try:
                _, ok = future.result()
                print(f"[{done}/{len(entries)}] {'ok' if ok else 'skip'} {entry['id']}", flush=True)
            except Exception as error:  # noqa: BLE001 - report and carry on
                failed += 1
                print(f"[{done}/{len(entries)}] FAILED {entry['id']}: {error}", flush=True)
    return len(entries) - failed, failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        nargs="+",
        choices=["all", "poly", "clean", "objaverse"],
        default=["clean", "poly"],
        help="catalog sources (default: clean poly; add objaverse for the big pull)",
    )
    parser.add_argument("--catalog", type=Path, default=ROOT / "training" / "cat_models_extra.json")
    parser.add_argument(
        "--from-catalog",
        type=Path,
        default=None,
        help="skip source discovery and download the GLBs listed in an existing catalog",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / ".scratch" / "cats_extra")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".scratch" / "hf")
    parser.add_argument("--attribution", type=Path, default=ROOT / "training" / "ATTRIBUTION_extra.md")
    parser.add_argument("--max-models", type=int, default=0)
    parser.add_argument("--max-faces", type=int, default=30000)
    parser.add_argument("--include-big-cats", action="store_true")
    parser.add_argument("--clean-all-kinds", action="store_true")
    parser.add_argument("--include-base", action="store_true")
    parser.add_argument("--poly-pages", type=int, default=8)
    parser.add_argument("--poly-delay", type=float, default=0.8)
    parser.add_argument("--poly-queries", nargs="+", default=None)
    parser.add_argument("--objaverse-shards", type=int, default=0, help="0 = all; use 1-2 for a smoke test")
    parser.add_argument("--metadata-workers", type=int, default=8)
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.from_catalog:
        entries = json.loads(args.from_catalog.read_text(encoding="utf-8"))
        if args.max_models > 0:
            entries = entries[: args.max_models]
        print(f"loaded {len(entries)} entries from {args.from_catalog}")
        if args.dry_run:
            for entry in entries[:20]:
                print(f"  {entry.get('source', '?'):<9} {entry['title']} | {entry.get('license')}")
            print("dry run: nothing downloaded")
            return
        if args.no_download:
            print("--no-download: nothing downloaded")
            return
        ok, failed = download_catalog(entries, args)
        print(f"downloaded {ok}/{len(entries)} GLBs to {args.out_dir}")
        if failed:
            print(f"{failed} downloads failed", file=sys.stderr)
        return

    if args.max_models < 0:
        raise SystemExit("--max-models must be >= 0")
    sources = set(args.source)
    if "all" in sources:
        sources = {"poly", "clean", "objaverse"}

    entries: list[dict] = []
    if args.include_base:
        entries.extend(base_candidates())
    if "poly" in sources:
        entries.extend(poly_candidates(args))
    if "clean" in sources:
        entries.extend(clean_candidates(args))
    if "objaverse" in sources:
        entries.extend(objaverse_candidates(args))

    entries = dedupe(entries)
    if args.max_models > 0:
        entries = entries[: args.max_models]
    if not entries:
        raise SystemExit("no candidates found; try a different source or filters")

    counts = Counter(entry["source"] for entry in entries)
    families = Counter(entry["family"] for entry in entries)
    print(
        f"candidates: {len(entries)} "
        f"({', '.join(f'{k} {v}' for k, v in sorted(counts.items()))}; "
        f"{', '.join(f'{k} {v}' for k, v in sorted(families.items()))})"
    )

    if args.dry_run:
        for entry in entries[:20]:
            print(f"  {entry['source']:<9} {entry['family']:<8} {entry['title']} | {entry['license']}")
        print("dry run: nothing written")
        return

    write_catalog(entries, args.catalog)
    write_attribution(entries, args.attribution)
    print(f"wrote {args.catalog}")
    print(f"wrote {args.attribution}")

    if not args.no_download:
        ok, failed = download_catalog(entries, args)
        print(f"downloaded {ok}/{len(entries)} GLBs to {args.out_dir}")
        if failed:
            print(f"{failed} downloads failed", file=sys.stderr)


if __name__ == "__main__":
    main()
