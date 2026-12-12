#!/usr/bin/env python3
"""Real-model check of the revised screening specification (protocol REAL-MODEL-2026-01).

Three steps, run from the repository root in this order:

  PYTHONPATH=soft python3 soft/experiment_real_model.py split \
      --metadata Data_Entry_2017_v2020.csv --archives images_001.zip images_002.zip images_003.zip
  PYTHONPATH=soft python3 soft/experiment_real_model.py scores \
      --archives images_001.zip images_002.zip images_003.zip
  PYTHONPATH=soft python3 soft/experiment_real_model.py evaluate

`split` needs only the metadata and the lists of file names in the archives.
`scores` needs torch and torchxrayvision and writes one row per image.
`evaluate` needs numpy only; it refuses to run unless the protocol file is
committed and unchanged, and records the commit in the results.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

from uncertainty_method.real_model import CENTERS, assign_parts, load_json, run, sha256_file, table_rows

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "soft" / "real_model_protocol_v1.json"
SCREENING_PROTOCOL = ROOT / "soft" / "screening_protocol_v2.json"
OUT = ROOT / "soft" / "article_uncertainty_results" / "real_model"


def png_names(archive: Path) -> list[str]:
    with zipfile.ZipFile(archive) as zf:
        return sorted(n for n in zf.namelist() if n.lower().endswith(".png"))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- split

def step_split(args) -> None:
    protocol = load_json(PROTOCOL)
    target = protocol["model"]["output_used"]
    meta = {row["Image Index"]: row for row in read_csv(Path(args.metadata))}
    in_archives = []
    for archive in args.archives:
        in_archives.extend(Path(n).name for n in png_names(Path(archive)))
    kept, excluded = [], {"not_in_metadata": 0, "other_view": 0}
    for name in sorted(set(in_archives)):
        row = meta.get(name)
        if row is None:
            excluded["not_in_metadata"] += 1
        elif row["View Position"] not in CENTERS:
            excluded["other_view"] += 1
        else:
            kept.append(row)
    parts = assign_parts(np.array([int(r["Patient ID"]) for r in kept]), int(protocol["seed"]),
                         protocol["split"]["shares"])
    rows = [{
        "image": r["Image Index"],
        "patient": int(r["Patient ID"]),
        "part": parts[int(r["Patient ID"])],
        "projection": r["View Position"],
        "center": CENTERS[r["View Position"]],
        "y": int(target in r["Finding Labels"].split("|")),
    } for r in kept]
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "real_model_split.csv", rows)
    summary = {"metadata_rows": len(meta), "images_in_archives": len(set(in_archives)), "images_kept": len(rows),
               "excluded": excluded, "patients": len(parts), "metadata_sha256": sha256_file(Path(args.metadata))}
    (OUT / "real_model_split_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------- scores

def load_model():
    import torch
    import torchxrayvision as xrv

    protocol = load_json(PROTOCOL)
    model = xrv.models.DenseNet(weights=protocol["model"]["weights"])
    model.eval()
    index = list(model.pathologies).index(protocol["model"]["output_used"])
    return torch, xrv, model, index


def prepare(xrv, png_bytes: bytes) -> np.ndarray:
    """Preprocessing of the protocol: 8-bit grayscale, xrv normalize, center crop, 224 x 224."""
    from PIL import Image

    image = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("L"))
    image = xrv.datasets.normalize(image, 255)[None, ...]
    image = xrv.datasets.XRayCenterCrop()(image)
    return xrv.datasets.XRayResizer(224)(image).astype(np.float32)


def score_batch(torch, xrv, model, index: int, batch: np.ndarray, check: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(logit before the sigmoid, the library's default output) for the chosen pathology.

    The default output is obtained from the same logits with the library's own
    normalization, which saves a second pass through the network; with `check`
    it is compared with model(x) itself.
    """
    with torch.no_grad():
        x = torch.from_numpy(batch)
        logits = model.classifier(model.features2(x))
        raw = xrv.models.op_norm(torch.sigmoid(logits), model.op_threshs)
        if check:
            difference = float((raw - model(x)).abs().max())
            if difference > 1e-5:
                sys.exit(f"default output differs from op_norm(sigmoid(logit)) by {difference}")
    return logits[:, index].double().numpy(), raw[:, index].double().numpy()


def step_scores(args) -> None:
    split = {r["image"]: r for r in read_csv(OUT / "real_model_split.csv")}
    out_path = OUT / "real_model_scores.csv"
    done = {r["image"] for r in read_csv(out_path)} if out_path.exists() else set()
    torch, xrv, model, index = load_model()
    torch.set_num_threads(args.threads)
    fields = ["image", "patient", "part", "projection", "center", "y", "logit", "raw_output"]
    with out_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if not done:
            writer.writeheader()
        for archive in args.archives:
            with zipfile.ZipFile(archive) as zf:
                todo = [n for n in png_names(Path(archive)) if Path(n).name in split and Path(n).name not in done]
                for start in range(0, len(todo), args.batch):
                    names = todo[start:start + args.batch]
                    batch = np.stack([prepare(xrv, zf.read(n)) for n in names])
                    z, raw = score_batch(torch, xrv, model, index, batch, check=start == 0)
                    for n, zi, ri in zip(names, z, raw):
                        writer.writerow({**split[Path(n).name], "logit": repr(float(zi)), "raw_output": repr(float(ri))})
                    fh.flush()
                    if (start // args.batch) % 20 == 0:
                        print(f"{Path(archive).name}: {start + len(names)}/{len(todo)}", flush=True)
    rows = read_csv(out_path)
    print(f"scores: {len(rows)} of {len(split)} images", flush=True)


# ---------------------------------------------------------------- evaluate

def protocol_commit() -> str:
    """Commit that last changed the protocol; fails if the file differs from that commit."""
    rel = str(PROTOCOL.relative_to(ROOT))
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", rel],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        sys.exit(f"{rel} is not committed or was modified: commit the verification plan before evaluating")
    return subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H %cI", "--", rel],
                          capture_output=True, text=True, check=True).stdout.strip()


def load_scores(path: Path) -> dict:
    rows = read_csv(path)
    return {
        "patient": np.array([int(r["patient"]) for r in rows]),
        "part": np.array([r["part"] for r in rows]),
        "center": np.array([int(r["center"]) for r in rows]),
        "y": np.array([int(r["y"]) for r in rows]),
        "logit": np.array([float(r["logit"]) for r in rows]),
        "raw_output": np.array([float(r["raw_output"]) for r in rows]),
    }


def step_evaluate(args) -> None:
    commit = protocol_commit()
    protocol, screening = load_json(PROTOCOL), load_json(SCREENING_PROTOCOL)
    recorded = protocol["rule"]["screening_protocol_sha256"]
    if sha256_file(SCREENING_PROTOCOL) != recorded:
        sys.exit("soft/screening_protocol_v2.json differs from the version named in the verification plan")
    scores_path = Path(args.scores) if args.scores else OUT / "real_model_scores.csv"
    results = run(load_scores(scores_path), protocol, screening)
    results["protocol_commit"] = commit
    results["protocol_sha256"] = sha256_file(PROTOCOL)
    results["scores_sha256"] = sha256_file(scores_path)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "real_model_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
    write_csv(OUT / "real_model_table.csv", table_rows(results))
    for system, r in results["primary"].items():
        print(f"{system}: quality={r['quality_decision']} decision_v2={r['decision_v2']} {r['reasons_v2']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("split")
    s.add_argument("--metadata", required=True)
    s.add_argument("--archives", nargs="+", required=True)
    s = sub.add_parser("scores")
    s.add_argument("--archives", nargs="+", required=True)
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--threads", type=int, default=2)
    s = sub.add_parser("evaluate")
    s.add_argument("--scores", default=None)
    for parser in sub.choices.values():
        parser.add_argument("--out", default=None, help="output folder (default: the results folder of the repository)")
    args = ap.parse_args()
    if args.out:
        global OUT
        OUT = Path(args.out)
    {"split": step_split, "scores": step_scores, "evaluate": step_evaluate}[args.step](args)


if __name__ == "__main__":
    main()
