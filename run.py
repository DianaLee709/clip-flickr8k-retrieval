"""Evaluate one or both pretrained CLIP checkpoints on the Flickr8k test split."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from retrieval import evaluate, rank

DATA_SHA256 = "f3bc4c3548ec1d9bb3c445c871cfcd3aca6003e3d4786e404fc9356b5215410d"
EXAMPLES = Path(__file__).parent / "examples" / "top1_review.csv"


def read_rows(path, limit):
    import pyarrow.parquet as pq
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != DATA_SHA256:
        raise ValueError("Unexpected test split. See README for the pinned file.")
    return pq.read_table(path).slice(0, limit).to_pylist()


def run_model(name, rows, queries, args):
    import clip
    import torch
    from PIL import Image
    model, preprocess = clip.load(name, device="cpu", download_root=str(args.weights))
    model.eval()

    @torch.no_grad()
    def encode(items, visual=False):
        parts = []
        for start in range(0, len(items), args.batch_size):
            batch = items[start:start + args.batch_size]
            if visual:
                inputs = []
                for row in batch:
                    with Image.open(io.BytesIO(row["image"]["bytes"])) as img:
                        inputs.append(preprocess(img.convert("RGB")))
                vector = model.encode_image(torch.stack(inputs))
            else:
                vector = model.encode_text(clip.tokenize(batch, truncate=True))
            parts.append(vector.float().numpy())
        return np.concatenate(parts)

    captions = [row[f"caption_{j}"] for row in rows for j in range(5)]
    images = encode(rows, visual=True)
    metrics = evaluate(images, encode(captions), np.repeat(np.arange(len(rows)), 5))
    ids, scores = rank(encode(queries), images, 5)
    return {"model": name, "images": len(rows), "captions": len(captions),
            "sha256": DATA_SHA256, "recall": metrics,
            "examples": [{"query": q, "image_rows": ix.tolist(), "scores": s.tolist()}
                         for q, ix, s in zip(queries, ids, scores)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/test.parquet"))
    p.add_argument("--model", choices=["ViT-B/32", "RN50", "both"], default="both")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--query", help="One English query instead of the eight examples")
    p.add_argument("--output", type=Path, default=Path("runs"))
    args = p.parse_args()
    if not 10 <= args.limit <= 1000 or args.batch_size < 1:
        p.error("Use 10–1000 images and a positive batch size")
    if not args.data.is_file():
        p.error("Missing test parquet. See README.")
    import torch
    torch.set_num_threads(4)
    rows = read_rows(args.data, args.limit)
    with EXAMPLES.open(encoding="utf-8") as f:
        queries = [args.query] if args.query else [row["query"] for row in csv.DictReader(f)]
    args.output.mkdir(parents=True, exist_ok=True)
    names = ["ViT-B/32", "RN50"] if args.model == "both" else [args.model]
    for name in names:
        result = run_model(name, rows, queries, args)
        dest = args.output / f"{name.replace('/', '-')}_{len(rows)}.json"
        dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(name, result["recall"], dest)


if __name__ == "__main__":
    main()
