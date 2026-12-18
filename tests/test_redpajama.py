"""Exercise sample construction and cache validation on a tiny offline fixture."""

import csv
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bpe_replay import _download
from bpe_replay.redpajama import SOURCES, WIDTH, audit, prepare


class RedPajamaTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.raw = folder / "raw"
        self.raw.mkdir()
        self.out = folder / "prepared"
        self.blocks = {}
        rng = random.Random(10)
        domains = {}
        for name in SOURCES:
            path = self.raw / f"{name}.jsonl"
            with path.open("wb") as stream:
                for _ in range(8):
                    text = "".join(rng.choices("abcdef123  ", k=16 * WIDTH))
                    row = {"text": text, "meta": {"language": "en"}}
                    stream.write(json.dumps(row).encode("utf-8") + b"\n")
            self.blocks[name] = path.read_bytes()
            domains[name] = {
                "file": path.name,
                "records": 8,
                "sha256": _download.sha256(path),
                "ranges": [{"start": 0, "source": name}],
            }
        pinned = folder / "manifest.json"
        pinned.write_text(json.dumps({"domains": domains}), encoding="utf-8")
        self.enterContext(patch.object(_download, "MANIFEST", pinned))

    def test_disjoint_nested_samples_and_audit(self):
        def selections():
            with (self.out / "selection.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            return {
                (name, split): [r for r in rows if r["source"] == name and r["split"] == split]
                for name in SOURCES
                for split in ("target", "reference")
            }

        small = prepare(self.raw, self.out, capacity=10)
        prefixes = selections()
        self.assertEqual([len(prefixes[k, "target"]) for k in SOURCES], [5, 3, 2])
        self.assertTrue(all(len(prefixes[k, "reference"]) == 30 for k in SOURCES))
        self.assertEqual(len(small["examples"]["wikipedia"]["target"].encode("utf-8")), WIDTH)
        prepare(self.raw, self.out, capacity=20)
        larger = selections()
        for key, prefix in prefixes.items():
            self.assertEqual(larger[key][: len(prefix)], prefix)
        self.assertEqual(
            audit(self.raw, self.out),
            {
                "distinct_excerpts": 200,
                "matrix_rows_verified": 200,
                "shared_documents": 0,
            },
        )

    def test_cache_tracks_settings_files_and_source_hashes(self):
        expected = prepare(self.raw, self.out, capacity=10)
        with patch("bpe_replay.redpajama._build", side_effect=AssertionError):
            self.assertEqual(prepare(self.raw, self.out, capacity=10), expected)
        (self.out / "selection.csv").write_bytes(b"broken")
        self.assertEqual(prepare(self.raw, self.out, capacity=10), expected)
        changed = prepare(self.raw, self.out, capacity=10, seed=7)
        self.assertNotEqual(
            expected["files_sha256"]["selection.csv"], changed["files_sha256"]["selection.csv"]
        )
        path = self.raw / "github.jsonl"
        path.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            prepare(self.raw, self.out, capacity=10, seed=7, download=True)
        self.assertEqual(path.read_bytes(), b"edited")

    def test_fetch_only_missing_files_after_verification(self):
        for name in ("github", "arxiv"):
            (self.raw / f"{name}.jsonl").unlink()
        with self.assertRaises(FileNotFoundError):
            prepare(self.raw, self.out, capacity=10)
        with (
            patch.object(_download, "_fetch", side_effect=[self.blocks["github"], b""]),
            self.assertRaisesRegex(ValueError, "pinned sample"),
        ):
            prepare(self.raw, self.out, capacity=10, download=True)
        self.assertFalse((self.raw / "github.jsonl").exists())
        with patch.object(
            _download, "_fetch", side_effect=lambda block: self.blocks[block["source"]]
        ) as fetch:
            prepare(self.raw, self.out, capacity=10, download=True)
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(audit(self.raw, self.out)["matrix_rows_verified"], 100)
