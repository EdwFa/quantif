#!/usr/bin/env python3
"""Real models through the balanced-binary specification (protocol REAL-MODEL-2026-02).

Steps, run from the repository root in this order:

  PYTHONPATH=soft python3 soft/experiment_real_model_2.py split --labels google2019_nih-chest-xray-labels.csv.gz
  PYTHONPATH=soft python3 soft/experiment_real_model_2.py fetch --images DIR --scratch DIR
  PYTHONPATH=soft python3 soft/experiment_real_model_2.py scores --images DIR
  PYTHONPATH=soft python3 soft/experiment_real_model_2.py evaluate

`split` needs only the label file shipped with torchxrayvision. `fetch` downloads
the twelve NIH archives one at a time, keeps the labelled images and deletes each
archive. `scores` needs torch and torchxrayvision. `evaluate` needs numpy only and
refuses to run unless the protocol file is committed and unchanged.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

from experiment_real_model import prepare, read_csv, score_batch, write_csv
from uncertainty_method.real_model import assign_parts, load_json, one_image_per_patient, sha256_file
from uncertainty_method.real_model_binary import CENTERS, run, table_rows

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "soft" / "real_model_protocol_v2.json"
RULE_PROTOCOL = ROOT / "soft" / "uncertainty_article_protocol.json"
OUT = ROOT / "soft" / "article_uncertainty_results" / "real_model_2"


# ---------------------------------------------------------------- split

def step_split(args) -> None:
    protocol = load_json(PROTOCOL)
    if sha256_file(Path(args.labels)) != protocol["data"]["labels_sha256"]:
        sys.exit("the label file differs from the version named in the verification plan")
    with gzip.open(args.labels, "rt", encoding="utf-8", newline="") as fh:
        labels = list(csv.DictReader(fh))
    column = protocol["data"]["target_column"]
    kept = [r for r in labels if r["View Position"] in CENTERS and r[column] in ("YES", "NO")]
    kept.sort(key=lambda r: r["Image Index"])
    patient = np.array([int(r["Patient ID"]) for r in kept])
    seed = int(protocol["seed"])
    parts = assign_parts(patient, seed, protocol["split"]["shares"])
    primary = one_image_per_patient(
        patient, np.random.default_rng(seed + int(protocol["seed_offsets"]["one_image_per_patient"])))
    rows = [{
        "image": r["Image Index"],
        "patient": int(r["Patient ID"]),
        "part": parts[int(r["Patient ID"])],
        "projection": r["View Position"],
        "center": CENTERS[r["View Position"]],
        "y": int(r[column] == "YES"),
        "primary": int(flag),
    } for r, flag in zip(kept, primary)]
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "real_model2_split.csv", rows)
    summary = {"label_rows": len(labels), "images_kept": len(rows), "excluded": len(labels) - len(rows),
               "patients": len(parts), "primary_images": int(primary.sum())}
    (OUT / "real_model2_split_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------- fetch

def step_fetch(args) -> None:
    protocol = load_json(PROTOCOL)
    wanted = {r["image"] for r in read_csv(OUT / "real_model2_split.csv")}
    images, scratch = Path(args.images), Path(args.scratch)
    images.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    for name in protocol["data"]["archives"]:
        archive = scratch / name
        keep = archive.exists()
        if not keep:
            subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "8", "--retry-delay", "5", "-C", "-",
                            "-o", str(archive), protocol["data"]["archive_url"].format(name=name)], check=True)
        found = 0
        with zipfile.ZipFile(archive) as zf:
            for entry in zf.namelist():
                base = Path(entry).name
                if base in wanted and not entry.startswith("__MACOSX"):
                    (images / base).write_bytes(zf.read(entry))
                    found += 1
        if not keep:
            archive.unlink()
        have = sum(1 for _ in images.glob("*.png"))
        print(f"{name}: {found} labelled images; {have} of {len(wanted)} in all", flush=True)
    missing = sorted(wanted - {p.name for p in images.glob("*.png")})
    print(f"missing: {len(missing)} {missing[:5]}", flush=True)


# ---------------------------------------------------------------- scores

def step_scores(args) -> None:
    import torch
    import torchxrayvision as xrv

    protocol = load_json(PROTOCOL)
    split = read_csv(OUT / "real_model2_split.csv")
    out_path = OUT / "real_model2_scores.csv"
    done = {r["image"] for r in read_csv(out_path)} if out_path.exists() else set()
    torch.set_num_threads(args.threads)
    models = {}
    for key, weights in protocol["models"].items():
        model = xrv.models.DenseNet(weights=weights)
        model.eval()
        models[key] = (model, list(model.pathologies).index(protocol["model_output"]))
    fields = list(split[0]) + [f"{kind}_{key}" for key in models for kind in ("logit", "raw")]
    todo = [r for r in split if r["image"] not in done]
    with out_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if not done:
            writer.writeheader()
        for start in range(0, len(todo), args.batch):
            rows = todo[start:start + args.batch]
            batch = np.stack([prepare(xrv, (Path(args.images) / r["image"]).read_bytes()) for r in rows])
            columns = {}
            for key, (model, index) in models.items():
                z, raw = score_batch(torch, xrv, model, index, batch, check=start == 0)
                columns[f"logit_{key}"], columns[f"raw_{key}"] = z, raw
            for i, r in enumerate(rows):
                writer.writerow({**r, **{k: repr(float(v[i])) for k, v in columns.items()}})
            fh.flush()
            if (start // args.batch) % 10 == 0:
                print(f"{start + len(rows)}/{len(todo)}", flush=True)
    print(f"scores: {len(read_csv(out_path))} of {len(split)} images", flush=True)


# ---------------------------------------------------------------- evaluate

def protocol_commit() -> str:
    rel = str(PROTOCOL.relative_to(ROOT))
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", rel],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        sys.exit(f"{rel} is not committed or was modified: commit the verification plan before evaluating")
    return subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H %cI", "--", rel],
                          capture_output=True, text=True, check=True).stdout.strip()


def load_scores(path: Path, models: list[str]) -> dict:
    rows = read_csv(path)
    table = {
        "patient": np.array([int(r["patient"]) for r in rows]),
        "part": np.array([r["part"] for r in rows]),
        "center": np.array([int(r["center"]) for r in rows]),
        "y": np.array([int(r["y"]) for r in rows]),
        "primary": np.array([int(r["primary"]) for r in rows]),
    }
    for key in models:
        table[f"logit_{key}"] = np.array([float(r[f"logit_{key}"]) for r in rows])
        table[f"raw_{key}"] = np.array([float(r[f"raw_{key}"]) for r in rows])
    return table


def step_evaluate(args) -> None:
    commit = protocol_commit()
    protocol, rule = load_json(PROTOCOL), load_json(RULE_PROTOCOL)
    if sha256_file(RULE_PROTOCOL) != protocol["rule"]["rule_protocol_sha256"]:
        sys.exit("soft/uncertainty_article_protocol.json differs from the version named in the verification plan")
    scores_path = Path(args.scores) if args.scores else OUT / "real_model2_scores.csv"
    results = run(load_scores(scores_path, list(protocol["models"])), protocol, rule)
    results["protocol_commit"] = commit
    results["protocol_sha256"] = sha256_file(PROTOCOL)
    results["scores_sha256"] = sha256_file(scores_path)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "real_model2_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    write_csv(OUT / "real_model2_table.csv", table_rows(results))
    for model, block in results["primary"].items():
        for system, r in block["systems"].items():
            print(f"{model} {system}: accuracy={r['accuracy_criterion']['status']} decision={r['decision']} {r['reasons']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("split")
    s.add_argument("--labels", required=True)
    s = sub.add_parser("fetch")
    s.add_argument("--images", required=True)
    s.add_argument("--scratch", required=True)
    s = sub.add_parser("scores")
    s.add_argument("--images", required=True)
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
    {"split": step_split, "fetch": step_fetch, "scores": step_scores, "evaluate": step_evaluate}[args.step](args)


if __name__ == "__main__":
    main()
