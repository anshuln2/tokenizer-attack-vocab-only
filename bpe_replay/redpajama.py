"""Sample UTF-8 windows and cache sparse per-window pretoken frequencies."""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tokenizers
from scipy.sparse import csr_matrix, load_npz, save_npz
from tokenizers import pre_tokenizers as pt

from ._download import sha256, sources

SOURCES = ("wikipedia", "github", "arxiv")
COPIES = (6, 10, 15)
WIDTH = 256
_MAX_WINDOWS = 24
_FILES = ["selection.csv", "vocabulary.json"] + [
    f"{source}_{split}.npz" for source in SOURCES for split in ("target", "reference")
]


def _tokenizer():
    return pt.Sequence(
        [pt.Digits(), pt.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=True)]
    )


def _excerpts(raw, rng):
    # The grid disallows overlap even when a character straddles a boundary.
    offset = rng.randrange(min(WIDTH, len(raw) - WIDTH + 1))
    starts = list(range(offset, len(raw) - WIDTH + 1, WIDTH))
    rng.shuffle(starts)
    kept = 0
    for pos in starts:
        try:
            text = raw[pos : pos + WIDTH].decode("utf-8")
        except UnicodeDecodeError:
            continue
        if text.strip():
            yield pos, text
            kept += 1
            if kept == _MAX_WINDOWS:
                break


def _select(source, info, raw_dir, seen, seed):
    rng = random.Random(f"{seed}-{source}")
    indices = list(range(info["records"]))
    rng.shuffle(indices)
    target_docs = set(indices[: len(indices) // 4])
    pools = {"target": [], "reference": []}
    with (raw_dir / info["file"]).open("rb") as records:
        for doc, line in enumerate(records):
            raw = json.loads(line)["text"].encode("utf-8")
            if len(raw) < WIDTH:
                continue
            pool = pools["target" if doc in target_docs else "reference"]
            for offset, text in _excerpts(raw, rng):
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                if digest not in seen:
                    seen.add(digest)
                    pool.append((doc + 1, offset, text))
    # Shuffle complete pools before taking prefixes so sizes stay nested.
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


def _build(raw_dir, folder, domains, settings):
    tokenizer = _tokenizer()
    word_ids, seen, stats, examples = {}, set(), {}, {}
    nref = 3 * settings["max_size"]
    with (folder / "selection.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("source", "split", "source_line", "byte_offset"))
        for name, copies in zip(SOURCES, COPIES):
            pools = _select(name, domains[name], raw_dir, seen, settings["seed"])
            stats[name], examples[name] = {}, {}
            for split, limit in (("target", nref // copies), ("reference", nref)):
                records = pools[split][:limit]
                if len(records) != limit:
                    raise ValueError(f"{name} {split} has {len(records)} excerpts, need {limit}")
                starts, cols, counts = [0], [], []
                for line, offset, text in records:
                    writer.writerow((name, split, line, offset))
                    freq = Counter(w for w, _ in tokenizer.pre_tokenize_str(text))
                    if sum(len(w) * n for w, n in freq.items()) != WIDTH:
                        raise ValueError(f"Byte count changed for {name} line {line}")
                    for word, count in freq.items():
                        cols.append(word_ids.setdefault(word, len(word_ids)))
                        counts.append(count)
                    starts.append(len(cols))
                matrix = csr_matrix(
                    (counts, cols, starts), shape=(limit, len(word_ids)), dtype=np.int32
                )
                save_npz(folder / f"{name}_{split}.npz", matrix)
                stats[name][split] = {
                    "windows": limit,
                    "documents": len({row[0] for row in records}),
                }
                examples[name][split] = records[0][2]
    (folder / "vocabulary.json").write_text(
        json.dumps(list(word_ids), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return dict(
        settings,
        selection=stats,
        examples=examples,
        pretokens=len(word_ids),
        files_sha256={name: sha256(folder / name) for name in _FILES},
    )


def _settings(domains, capacity, seed):
    return {
        "schema": 1,
        "max_size": capacity,
        "seed": seed,
        "width": WIDTH,
        "max_per_document": _MAX_WINDOWS,
        "tokenizers_version": tokenizers.__version__,
        "source_sha256": {name: domains[name]["sha256"] for name in SOURCES},
    }


def _valid(folder, manifest, settings):
    if not isinstance(manifest.get("files_sha256"), dict):
        return False
    if not all(key in manifest for key in ("selection", "pretokens", "examples")):
        return False
    return all(manifest.get(k) == v for k, v in settings.items()) and all(
        (folder / name).is_file() and manifest["files_sha256"].get(name) == sha256(folder / name)
        for name in _FILES
    )


def prepare(raw_dir, output_dir, *, capacity=5000, seed=18471, download=False, force=False):
    """Return the manifest, rebuilding files when input hashes or parameters change.

    Capacity is the number of target excerpts across all domains. Each independent
    reference panel contains 3 × capacity excerpts from a separate document pool.
    Copying the target panel for the control experiment happens downstream.
    """
    if not isinstance(capacity, int) or capacity <= 0 or capacity % 10:
        raise ValueError("Use a positive multiple of ten for capacity")
    raw_dir, folder = Path(raw_dir), Path(output_dir)
    if raw_dir.resolve() == folder.resolve():
        raise ValueError("Choose a separate output directory for the prepared samples")
    domains = sources(raw_dir, download=download)
    settings = _settings(domains, capacity, seed)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    if not force and path.is_file():
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            manifest = {}
        if isinstance(manifest, dict) and _valid(folder, manifest, settings):
            return manifest
    # Publish files only once every requested split has been built successfully.
    with TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp)
        manifest = _build(raw_dir, staged, domains, settings)
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for name in [*_FILES, "manifest.json"]:
            (staged / name).replace(folder / name)
    return manifest


def audit(raw_dir, output_dir):
    """Verify every selected byte interval and independently reconstruct each sparse row."""
    raw_dir, folder = Path(raw_dir), Path(output_dir)
    domains = sources(raw_dir)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    settings = _settings(domains, manifest["max_size"], manifest["seed"])
    if not _valid(folder, manifest, settings):
        raise ValueError("Prepared sample checksums or settings differ from this manifest")
    words = json.loads((folder / "vocabulary.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    with (folder / "selection.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["source"], row["split"]].append(
                (int(row["source_line"]), int(row["byte_offset"]))
            )
    tokenizer = _tokenizer()
    seen = set()
    for source, copies in zip(SOURCES, COPIES):
        with (raw_dir / domains[source]["file"]).open("rb") as f:
            records = {i: json.loads(line)["text"].encode("utf-8") for i, line in enumerate(f, 1)}
        offsets = defaultdict(list)
        nref = 3 * manifest["max_size"]
        target = {line for line, _ in groups[source, "target"]}
        for split, limit in (("target", nref // copies), ("reference", nref)):
            rows = groups.pop((source, split))
            matrix = load_npz(folder / f"{source}_{split}.npz").tocsr()
            matrix.check_format(full_check=True)
            if matrix.shape[0] != limit or len(rows) != limit:
                raise ValueError(f"Wrong sample count in {source} {split}")
            for i, (line, pos) in enumerate(rows):
                if split == "reference" and line in target:
                    raise ValueError(f"Source document shared between splits in {source}")
                offsets[line].append(pos)
                raw = records[line][pos : pos + WIDTH]
                if pos < 0 or len(raw) != WIDTH or raw in seen:
                    raise ValueError(f"Invalid or duplicate excerpt in {source} {split} row {i}")
                seen.add(raw)
                freq = Counter(w for w, _ in tokenizer.pre_tokenize_str(raw.decode("utf-8")))
                a, b = matrix.indptr[i : i + 2]
                saved = {
                    words[col]: int(count) for col, count in zip(matrix.indices[a:b], matrix.data[a:b])
                }
                if len(freq) != b - a or freq != saved:
                    raise ValueError(f"Wrong pretoken counts in {source} {split} row {i}")
        for starts in offsets.values():
            starts.sort()
            if len(starts) > _MAX_WINDOWS or any(b - a < WIDTH for a, b in pairwise(starts)):
                raise ValueError(f"Overlapping excerpts or too many samples per document in {source}")
    if groups:
        raise ValueError("Unknown source or split in selection.csv")
    return {
        "distinct_excerpts": len(seen),
        "matrix_rows_verified": len(seen),
        "shared_documents": 0,
    }
