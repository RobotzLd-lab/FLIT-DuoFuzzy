"""Measure real EIT parameter variants against a frozen current GUI configuration.

All probes run sequentially through the visualization data thread. No planner
implementation, timing, model, scene, or solution reporting is modified.
"""
import argparse
import copy
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "ompl/pdt/build-fuzzy"
ENTRY = ROOT / "ompl/pdt/parameters/demo/visualization_demo.json"
DEFAULTS = ROOT / "ompl/pdt/parameters/defaults/planners"
EIT = "defaultEITstar"
FLIT = "default_FLITSTAR_RULES_V2"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(folder):
    entry = read(ENTRY)
    eit = read(DEFAULTS / "default_eitstar.json")["planner"][EIT]
    flit = read(DEFAULTS / "default_FLITSTAR_RULES_V2.json")["planner"][FLIT]
    model = Path(flit["tensorFile"])
    files = [ENTRY, DEFAULTS / "default_eitstar.json",
             DEFAULTS / "default_FLITSTAR_RULES_V2.json", model,
             Path(str(model) + ".json"), BUILD / "bin/visualization_compatibility_check"]
    context_path = Path(entry["context"][entry["experiment"]["context"]]["contextFile"])
    files.append(context_path)
    write(folder / "snapshot.json", dict(entry=entry, eit=eit, flit=flit,
          context=read(context_path), sha256={str(p): sha(p) for p in files}))


def probe(folder, frozen, label, planner, options=None):
    out = folder / label
    out.mkdir(parents=True, exist_ok=False)
    cfg = copy.deepcopy(frozen["entry"])
    cfg["experiment"].update(executable="visualization_compatibility_check",
        planner=planner, loadDefaultPlannerConfig=False,
        maxIterations=30000, compatibilityFrames=30000,
        compatibilityTimeSeconds=.25, compatibilityOutput=str(out / "trace.json"))
    # Resolve the frozen scene so later edits cannot change a recorded trial.
    cfg["context"].update(copy.deepcopy(frozen["context"]["context"]))
    cfg["planner"] = {planner: copy.deepcopy(frozen["eit" if planner == EIT else "flit"])}
    cfg["planner"][planner]["options"].update(options or {})
    write(out / "config.json", cfg)
    result = subprocess.run([str(BUILD / "bin/visualization_compatibility_check"),
        "-c", str(out / "config.json")], cwd=BUILD, capture_output=True, text=True, timeout=60)
    (out / "check.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    trace = read(out / "trace.json")
    events = []
    previous = float("inf")
    for row in trace["frames"]:
        if row["cost"] is not None and row["cost"] < previous:
            events.append({"time": row["time"], "cost": row["cost"]})
            previous = row["cost"]
    first = events[0] if events else {"time": None, "cost": None}
    window = [e for e in events if e["time"] <= .15]
    report = dict(label=label, planner=planner, options=options or {},
        seed=cfg["experiment"]["seed"], first_time=first["time"], first_cost=first["cost"],
        events=events, drop_by_015=(1-window[-1]["cost"]/window[0]["cost"]) if window else None,
        valid=trace["valid"], covered_time=trace["frames"][-1]["time"])
    write(out / "summary.json", report)
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", type=Path, help="JSON EIT options, repeat each variant five times")
    parser.add_argument("--variants", type=Path, help="JSON list of additional EIT parameter variants")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if not (folder / "snapshot.json").exists():
        snapshot(folder)
    frozen = read(folder / "snapshot.json")
    reports = []
    if args.variants:
        for i, opts in enumerate(read(args.variants)):
            reports.append(probe(folder, frozen, f"{args.variants.stem}_{i:02d}", EIT, opts))
            write(folder / f"{args.variants.stem}_results.json", reports)
        return
    if args.verify:
        options = read(args.verify)
        for i in range(5):
            for label, planner, opts in [("flit", FLIT, {}), ("eit_default", EIT, {}),
                                          ("eit_tuned", EIT, options)]:
                reports.append(probe(folder, frozen, f"verify_{i}_{label}", planner, opts))
    else:
        reports.append(probe(folder, frozen, "flit_baseline", FLIT))
        reports.append(probe(folder, frozen, "eit_baseline", EIT))
        variants = [dict(radiusFactor=r, numInitialCollisionChecks=c)
                    for r in [1.001] for c in [15, 31, 63, 127]]
        variants += [dict(batchSize=b, numInitialCollisionChecks=c)
                     for b in [50, 150, 200, 300] for c in [15, 63]]
        for i, opts in enumerate(variants):
            reports.append(probe(folder, frozen, f"screen_{i:02d}", EIT, opts))
            write(folder / "screen.json", reports)
    write(folder / ("verification.json" if args.verify else "screen.json"), reports)


if __name__ == "__main__":
    main()
