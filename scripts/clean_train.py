"""Train rows of the clean-harvest run table (``configs/clean_v1.csv``, ``medinterp.clean``) on core train tokens,
resumable (build spec WP2b; protocol sections 2, 5 and 6).

The tokens of each (encoder, normalisation) group are read once from the harvest with the normalisation of protocol
section 2 (``HarvestActivations``: dataset-balanced mean as centre, one scale; or whitened) and kept as float16 train
tokens per dataset; the SAE's decoder bias starts at zero, which is that centre. Each row becomes ``<out>/<run_id>/``
as in ``medinterp.sweep.train_run``; finished runs are skipped. When the time budget is used up the running row
saves its state, ``<out>/STATE.json`` gets ``{"finished": false, ...}`` and the script exits with code 0.

``--devices cuda:0,cuda:1`` splits the unfinished rows between one child process per device (balanced by run units).

Harvest roots: ``--harvest`` (repeatable) holds ``<encoder>/<dataset>/tokens.npy``; the datasets of one encoder may sit
in different roots. ``--harvest-for <encoder>=<root>`` names a root of ``<dataset>/tokens.npy`` directly; given more
than once for an encoder, each dataset is read from the first of its roots that holds it.

``--resume-from`` names the ``runs`` folder of an earlier Kaggle run; the listed rows that were paused there continue
from their saved step.

Run (Kaggle T4 x2):
  python scripts/clean_train.py --rows 0:116 --devices cuda:0,cuda:1 --harvest <root> --ids-dir <ids> \
    --label-dir <labels> --split <v1.csv> --out /kaggle/working/runs --time-budget-hours 11
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from medinterp.data.harvest_reader import HarvestActivations, merged_dataset_roots, merged_root
from medinterp.data.image_table import DATASETS, manifests_from_ids, read_harvest_ids
from medinterp.data.splits import split_masks
from medinterp.runinfo import git_revision, package_versions, sha256_file
from medinterp.sweep import copy_unfinished_runs, parse_rows, token_covariance, train_run

REPO = Path(__file__).resolve().parents[1]
CHUNK_IMAGES = 512


def train_tokens(reader: HarvestActivations, masks: dict, datasets: list[str]) -> dict[str, np.ndarray]:
    """Normalised tokens of the train images, float16 ``[n_train_images * n_patches, d]`` per dataset."""
    out = {}
    for d in datasets:
        rows = np.flatnonzero(masks[d]["train"])
        parts = [reader.tokens(d, rows[i:i + CHUNK_IMAGES]).numpy().astype(np.float16)
                 for i in range(0, rows.size, CHUNK_IMAGES)]
        out[d] = np.concatenate(parts)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO / "configs/clean_v1.csv")
    ap.add_argument("--rows", required=True, help="'a:b' (half-open) or '3,5,9'")
    ap.add_argument("--harvest", type=Path, action="append", default=[])
    ap.add_argument("--harvest-for", action="append", default=[], help="<encoder>=<root of <dataset>/tokens.npy>")
    ap.add_argument("--merge-dir", type=Path, default=Path("/tmp/medinterp_merged"))
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--ids-dir", type=Path, required=True)
    ap.add_argument("--label-dir", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", help="default: cuda, else mps, else cpu")
    ap.add_argument("--devices", help="comma-separated devices; one child process each")
    ap.add_argument("--time-budget-hours", type=float, default=10.0)
    ap.add_argument("--state-every", type=int, default=2_000)
    ap.add_argument("--state-file", default="STATE.json")
    ap.add_argument("--resume-from", type=Path, action="append", default=[],
                    help="run folder root of an earlier run whose paused rows are continued")
    args = ap.parse_args()
    if args.resume_from:    # done once, before any child process starts
        table = pd.read_csv(args.config)
        run_ids = [table.loc[r, "run_id"] for r in parse_rows(args.rows, len(table))]
        print(f"continuing paused runs: {copy_unfinished_runs(args.resume_from, args.out, run_ids)}", flush=True)
    if args.devices:
        return run_parallel(args)

    t_start = time.time()
    deadline = t_start + args.time_budget_hours * 3600
    table = pd.read_csv(args.config)
    rows = parse_rows(args.rows, len(table))
    device = args.device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    log_file = open(args.out / "clean_train.log", "a")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    todo = [r for r in rows if not (args.out / table.loc[r, "run_id"] / "DONE.json").exists()]
    log(f"rows {args.rows}: {len(rows)} listed, {len(todo)} not finished; device {device}; "
        f"budget {args.time_budget_hours} h")
    state = {"finished": True, "rows": args.rows, "done": [], "paused": None}
    if todo:
        explicit: dict[str, list[Path]] = {}
        for v in args.harvest_for:
            enc, root = v.split("=", 1)
            explicit.setdefault(enc, []).append(Path(root))
        manifests = manifests_from_ids(read_harvest_ids(args.ids_dir), args.label_dir)
        masks = split_masks(pd.read_csv(args.split, dtype=str), {d: manifests[d] for d in args.datasets})
        base_info = {"split_sha256": sha256_file(args.split), "git_revision": git_revision(REPO),
                     "packages": package_versions(), "config_file": str(args.config)}
        loaded_key, data, group_info, train_cov = None, None, None, None
        for r in todo:
            row = table.loc[r]
            key = (row.encoder, row.normalisation)
            if key != loaded_key:
                data, train_cov = None, None     # free the previous group's tokens before reading the next
                if row.encoder not in explicit:
                    root = merged_root(row.encoder, args.harvest, args.datasets, args.merge_dir)
                elif len(explicit[row.encoder]) == 1:
                    root = explicit[row.encoder][0]
                else:
                    root = merged_dataset_roots(row.encoder, explicit[row.encoder], args.datasets, args.merge_dir)
                log(f"reading {row.encoder} ({row.normalisation}) from {root}")
                reader = HarvestActivations(root, masks, row.normalisation, datasets=args.datasets)
                data = train_tokens(reader, masks, args.datasets)
                centre = reader.stats["centre"]
                group_info = {"encoder": row.encoder, "normalisation": row.normalisation,
                              "scale": float(reader.stats["scale"]),
                              "centre_sha256": hashlib.sha256(np.ascontiguousarray(centre).tobytes()).hexdigest(),
                              "n_train_images": {d: int(masks[d]["train"].sum()) for d in args.datasets},
                              "n_train_tokens": {d: int(a.shape[0]) for d, a in data.items()}}
                loaded_key = key
                log(f"{row.encoder}: d = {reader.d_model}, train tokens {group_info['n_train_tokens']}")
            run_dir = args.out / row.run_id

            def run_logger(msg: str, rid=row.run_id, run_dir=run_dir) -> None:
                log(f"{rid} {msg}")
                run_dir.mkdir(parents=True, exist_ok=True)
                with open(run_dir / "train.log", "a") as f:
                    f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")

            train_rows = {d: np.arange(a.shape[0]) for d, a in data.items()}
            if row.decoder == "frozen_covariance" and train_cov is None:     # shared by the group's rows
                train_cov = token_covariance(data, train_rows)
                log(f"{row.encoder}: train-token covariance")
            res = train_run(row, data, train_rows, args.out, device, deadline, run_logger, args.state_every,
                            run_info={**base_info, **group_info}, train_cov=train_cov)
            log(f"row {r} {row.run_id}: {res.status} at step {res.step} ({res.seconds / 60:.1f} min)")
            if res.status == "paused":
                state.update(finished=False, paused=row.run_id)
                break
            state["done"].append(row.run_id)
    state["elapsed_hours"] = (time.time() - t_start) / 3600
    (args.out / args.state_file).write_text(json.dumps(state, indent=2))
    log(f"state: {state}")


def run_parallel(args) -> None:
    """Split the unfinished rows over the devices and run one child per device. Rows go to devices in table order,
    balanced by run units, so each child reads as few (encoder, normalisation) groups as possible."""
    table = pd.read_csv(args.config)
    rows = [r for r in parse_rows(args.rows, len(table))
            if not (args.out / table.loc[r, "run_id"] / "DONE.json").exists()]
    devices = args.devices.split(",")
    load, assigned = [0.0] * len(devices), [[] for _ in devices]
    for r in sorted(rows, key=lambda r: -table.loc[r, "run_units"]):
        i = load.index(min(load))
        load[i] += float(table.loc[r, "run_units"])
        assigned[i].append(r)
    args.out.mkdir(parents=True, exist_ok=True)
    shared = ["--config", str(args.config), "--merge-dir", str(args.merge_dir), "--ids-dir", str(args.ids_dir),
              "--label-dir", str(args.label_dir), "--split", str(args.split), "--out", str(args.out),
              "--time-budget-hours", str(args.time_budget_hours), "--state-every", str(args.state_every),
              "--datasets", *args.datasets]
    for h in args.harvest:
        shared += ["--harvest", str(h)]
    for v in args.harvest_for:
        shared += ["--harvest-for", v]
    procs = []
    for i, (device, mine) in enumerate(zip(devices, assigned)):
        if not mine:
            continue
        # Each child gets its own merge folder so two children never relink the same folder at once.
        cmd = [sys.executable, __file__, *shared, "--rows", ",".join(map(str, sorted(mine))), "--device", device,
               "--state-file", f"STATE_{i}.json"]
        cmd[cmd.index("--merge-dir") + 1] = str(args.merge_dir / f"child{i}")
        print(f"{device}: {len(mine)} rows ({load[i]:.2f} run units)", flush=True)
        procs.append((i, subprocess.Popen(cmd)))
    codes = [p.wait() for _, p in procs]
    parts = [json.loads((args.out / f"STATE_{i}.json").read_text()) for i, _ in procs
             if (args.out / f"STATE_{i}.json").exists()]
    state = {"finished": all(c == 0 for c in codes) and all(s["finished"] for s in parts) and len(parts) == len(procs),
             "rows": args.rows, "children": parts, "exit_codes": codes}
    (args.out / args.state_file).write_text(json.dumps(state, indent=2))
    print(json.dumps(state, indent=2), flush=True)
    if any(codes):
        sys.exit(1)


if __name__ == "__main__":
    main()
