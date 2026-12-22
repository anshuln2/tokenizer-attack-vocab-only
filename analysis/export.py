"""Refresh the portable analysis snapshot from a complete local outputs/analysis tree."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import shutil

from PIL import Image

DEST = Path(__file__).resolve().parent
SOURCE = DEST.parent / "outputs" / "analysis"


def encode(source):
    target = (DEST / "plots" / source.relative_to(SOURCE / "png")).with_suffix(".webp")
    if target.exists() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with Image.open(source) as image:
        image.save(tmp, format="WEBP", lossless=True, exact=True, method=2, quality=20)
        with Image.open(tmp) as result:
            if image.convert("RGBA").tobytes() != result.convert("RGBA").tobytes():
                raise ValueError(f"Pixel mismatch in {target}")
    tmp.replace(target)


def export_pages():
    for src in (SOURCE / "html").rglob("*"):
        if not src.is_file() or src.suffix not in {".html", ".js", ".csv", ".json", ".bin", ".txt"}:
            continue
        if src.name in {"settings.html", "alpha.html", "settings-linked.html", "dec19_update_standalone.html"}:
            continue  # superseded, embedded versions
        dest = DEST / src.relative_to(SOURCE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".csv":
            dest.write_text(src.read_text())
        elif src.suffix in {".html", ".js", ".txt"}:
            text = src.read_text()
            if src.suffix != ".txt":
                text = text.replace("../png/", "../plots/").replace(".png", ".webp")
                text = text.replace("Full noiseless PNG", "Full noiseless plot").replace("Full sampled PNG", "Full sampled plot")
            dest.write_text("\n".join(line.rstrip() for line in text.splitlines()).rstrip() + "\n")
        else:
            shutil.copyfile(src, dest)
    code = DEST / "scripts" / "averaging_evidence.py"
    code.parent.mkdir(exist_ok=True)
    code.write_text((SOURCE / "scripts" / code.name).read_text().rstrip() + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    plots = sorted((SOURCE / "png").glob("**/*.png"))
    if not plots:
        parser.error("No local analysis plots")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(encode, plots), 1):
            if i % 100 == 0:
                print(f"Checked {i}/{len(plots)} plots", flush=True)
    export_pages()
