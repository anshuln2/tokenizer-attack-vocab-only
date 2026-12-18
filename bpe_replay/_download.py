"""Fetch the exact RedPajama records used for the experiment."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

MANIFEST = Path(__file__).resolve().parents[1] / "reference" / "redpajama_manifest.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(block):
    import requests

    start, size = block["start"], block["bytes"]
    span = f"{start}-{start + size - 1}"
    headers = {"Accept-Encoding": "identity", "Range": f"bytes={span}"}
    for attempt in range(4):
        try:
            with requests.get(block["url"], headers=headers, stream=True, timeout=(12, 75)) as reply:
                reply.raise_for_status()
                # Reject a server that ignored Range before reading the entire shard.
                if reply.status_code != 206 or not reply.headers.get("Content-Range", "").startswith(
                    f"bytes {span}/"
                ):
                    raise ValueError(f"Unexpected byte range for {block['url']}")
                data = reply.content
                if len(data) != size or hashlib.sha256(data).hexdigest() != block["sha256"]:
                    raise ValueError(f"Corrupt range {span} from {block['url']}")
                return data
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def _assemble(domain, info, dest):
    id_field = {"wikipedia": "url", "github": "id", "arxiv": "arxiv_id"}[domain]
    seen, ids = set(), set()
    blocks = info["ranges"]
    with dest.open("wb") as out, ThreadPoolExecutor(max_workers=3) as pool:
        for block, data in zip(blocks, pool.map(_fetch, blocks)):
            # The first and last records of a range can be partial.
            for line in data.split(b"\n")[int(block["start"] > 0) : -1]:
                if not line.strip():
                    continue
                record = json.loads(line)
                meta = record["meta"]
                if domain == "wikipedia" and meta.get("language") != "en":
                    continue
                text = record["text"].encode("utf-8")
                key = hashlib.sha256(text).digest()
                doc_id = meta.get(id_field)
                if not text or key in seen or (doc_id and doc_id in ids):
                    continue
                seen.add(key)
                if doc_id:
                    ids.add(doc_id)
                out.write(line + b"\n")
    if len(seen) != info["records"] or sha256(dest) != info["sha256"]:
        raise ValueError(f"Downloaded {domain} records differ from the pinned sample")


def sources(raw_dir, *, download=False):
    """Check present files and optionally fill missing ones after all hashes match."""
    domains = json.loads(MANIFEST.read_text(encoding="utf-8"))["domains"]
    missing = {}
    for domain, info in domains.items():
        path = raw_dir / info["file"]
        if not path.is_file():
            missing[domain] = info
        elif sha256(path) != info["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {path}. Use a separate directory for the pinned sample."
            )
    if missing and not download:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} data in {raw_dir}. Set download=True to fetch the pinned sample."
        )
    if missing:
        raw_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=raw_dir) as tmp:
            for domain, info in missing.items():
                _assemble(domain, info, Path(tmp) / info["file"])
            for info in missing.values():
                (Path(tmp) / info["file"]).replace(raw_dir / info["file"])
            if not (raw_dir / "manifest.json").exists():
                (raw_dir / "manifest.json").write_bytes(MANIFEST.read_bytes())
    return domains
