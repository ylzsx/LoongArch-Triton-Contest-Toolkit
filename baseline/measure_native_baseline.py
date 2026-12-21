#!/usr/bin/env python3
"""Measure the official PyTorch native baseline **on the current machine**.

Why a dedicated script: the evaluation machine is not necessarily the dev
machine, and the scoring formula divides by this baseline, so it has to be
measured once on the machine that will run the evaluation.

Only PyTorch is exercised (tutorials_native/ holds torch-only copies of the
tutorials), therefore:
  - it does not depend on Triton being able to compile or run (02/05 are
    unusable on the base snapshot but their native side can still be frozen)
  - the measurement path is byte-identical to the official one (same
    Benchmark, do_bench, x_vals and metric)

Typical usage:
  # freeze for the first time on an evaluation machine (3 rounds, median)
  python measure_native_baseline.py --threads 4 --repeat 3 --out baseline-<host>

  # compare against an existing frozen baseline (when moving machines)
  python measure_native_baseline.py --compare baseline-ref/official-native-baseline.tsv

  # only a subset of programs
  python measure_native_baseline.py --programs 01,06

Outputs (inside --out):
  official-native-baseline.tsv   drop-in replacement for the frozen table
  native-per-shape.tsv           per-shape detail with round count and CV
  machine.json                   machine and software-stack fingerprint
  logs/<program>.run<N>.log       raw output
"""
import argparse
import json
import math
import os
import pathlib
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
TUT = HERE / "tutorials_native"

# program -> (script, official baseline column, unit)
PROGRAMS = {
    "01": ("01-vector-add-native.py", "TorchCPU", "GB/s"),
    "02": ("02-fused-softmax-native.py", "TorchCPU (native)", "GB/s"),
    "03": ("03-matrix-multiplication-native.py", "TorchCPU (native)", "GFLOPS"),
    "04": ("04-blocked-matmul-native.py", "TorchCPU (native) float32", "GFLOPS"),
    "05": ("05-layer-norm-native.py", "Torch", "GB/s"),
    "06": ("06-matrix-vector-multiplication-native.py", "TorchCPU (native)", "GFLOPS"),
}
FULL_NAMES = {
    "01": "01-vector-add",
    "02": "02-fused-softmax",
    "03": "03-matrix-multiplication",
    "04": "04-blocked-matmul",
    "05": "05-layer-norm",
    "06": "06-matrix-vector-multiplication",
}


# ---------------------------------------------------------------- environment
def physical_cores():
    """Return one logical CPU id per physical core (SMT siblings removed)."""
    base = pathlib.Path("/sys/devices/system/cpu")
    if not base.exists():
        return []
    seen, cpus = set(), []
    for d in sorted(base.glob("cpu[0-9]*"), key=lambda p: int(p.name[3:])):
        topo = d / "topology"
        try:
            pkg = (topo / "physical_package_id").read_text().strip()
            core = (topo / "core_id").read_text().strip()
        except OSError:
            continue
        key = (pkg, core)
        if key in seen:
            continue
        seen.add(key)
        cpus.append(int(d.name[3:]))
    return sorted(cpus)


def cpu_model():
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def machine_info(threads, rep_ms, repeat):
    info = {
        "cpu_model": cpu_model(),
        "physical_cores": physical_cores(),
        "n_physical": len(physical_cores()),
        "kernel": platform.release(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "threads": threads,
        "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "KMP_AFFINITY", "GOMP_CPU_AFFINITY")},
        "rep_ms": rep_ms,
        "repeat": repeat,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        info["torch_parallel"] = torch.__config__.parallel_info().strip().splitlines()[:8]
    except Exception as e:  # noqa: BLE001
        info["torch_error"] = repr(e)
    try:
        info["governor"] = pathlib.Path(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
        info["cpu_mhz_cur"] = pathlib.Path(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read_text().strip()
    except OSError:
        pass
    return info


# ---------------------------------------------------------------- parsing
def parse_table(text):
    """Parse a perf_report table into (header, rows of floats)."""
    header = None
    rows = []
    for line in text.splitlines():
        s = line.rstrip()
        if not s.strip():
            continue
        if re.search(r"(GB/s|GFLOPS)\)?\s*$", s) and re.search(r"\b(size|M|N)\b", s):
            header = re.split(r"\s{2,}", s.strip())
            continue
        if header and re.match(r"^\s*\d+\s", s):
            parts = s.split()
            try:
                nums = [float(x) for x in parts]
            except ValueError:
                continue
            if len(nums) == len(header) + 1:      # pandas row index column
                nums = nums[1:]
            if len(nums) != len(header):
                continue
            rows.append(nums)
    return header, rows


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def _norm(name):
    return re.sub(r"\s*\((GB/s|GFLOPS)\)\s*$", "", name).strip()


def find_column(header, want):
    """Tolerate unit suffixes in the header: exact match first, then prefix."""
    norm = [_norm(h) for h in header]
    if want in norm:
        return norm.index(want)
    for i, h in enumerate(norm):
        if h.startswith(want):
            return i
    return -1


def collect(program, text, column):
    header, rows = parse_table(text)
    if header is None or not rows:
        return None, f"no table parsed ({len(text)} bytes)"
    ci = find_column(header, column)
    if ci < 0:
        return None, f"column {column!r} not in header {header}"
    vals = [r[ci] for r in rows if len(r) > ci]
    return {"shapes": len(vals), "values": vals, "gm": geomean(vals)}, None


# ---------------------------------------------------------------- main
def run_one(script, threads, log_path):
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["TRITON_DEFAULT_BACKEND"] = "cpu"
    env.pop("TRITON_CACHE_DIR", None)
    t0 = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.run([sys.executable, str(script)], env=env,
                              stdout=logf, stderr=subprocess.STDOUT)
    return proc.returncode, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=0, help="thread count; defaults to the physical core count")
    ap.add_argument("--repeat", type=int, default=3, help="number of full sweeps; the median is reported")
    ap.add_argument("--programs", default="01,02,03,04,05,06")
    ap.add_argument("--out", default="baseline-measured")
    ap.add_argument("--compare", default=None, help="compare against an existing official-native-baseline.tsv")
    ap.add_argument("--tolerance", type=float, default=0.15,
                    help="relative-deviation warning threshold when comparing, default 0.15")
    ap.add_argument("--no-pin", action="store_true", help="do not pin to physical cores")
    args = ap.parse_args()

    progs = [p.strip() for p in args.programs.split(",") if p.strip()]
    for p in progs:
        if p not in PROGRAMS:
            raise SystemExit(f"unknown program {p}; choose from {list(PROGRAMS)}")

    cores = physical_cores()
    threads = args.threads or (len(cores) if cores else os.cpu_count() or 1)
    outdir = pathlib.Path(args.out)
    (outdir / "logs").mkdir(parents=True, exist_ok=True)

    info = machine_info(threads, None, args.repeat)
    info["measured_cores"] = cores
    print(f"machine: {info['cpu_model']}  physical cores={len(cores)}  threads={threads}")
    if info.get("torch_threads") != threads:
        print(f"WARN: torch.get_num_threads()={info.get('torch_threads')} != {threads}")

    # pin one process per physical core to avoid migration and SMT contention
    if not args.no_pin and cores:
        try:
            os.sched_setaffinity(0, cores)
            info["affinity"] = cores
            print(f"pinned to cores {cores}")
        except OSError as e:
            print(f"WARN: failed to set affinity ({e}), continuing")

    results, failures = {}, []
    for p in progs:
        script, column, unit = PROGRAMS[p]
        per_round = []
        for r in range(1, args.repeat + 1):
            log = outdir / "logs" / f"{FULL_NAMES[p]}.run{r}.log"
            print(f"[{FULL_NAMES[p]}] run {r}/{args.repeat} ...", flush=True)
            rc, dt = run_one(TUT / script, threads, log)
            text = log.read_text(errors="ignore")
            got, err = collect(p, text, column)
            if rc != 0 or got is None:
                msg = err or f"exit={rc}"
                print(f"  FAILED: {msg} (see {log})")
                failures.append((p, r, msg))
                continue
            per_round.append(got)
            print(f"  GM({column}) = {got['gm']:.3f} {unit}  [{got['shapes']} shapes, {dt/60:.1f} min]")
        if not per_round:
            continue
        gms = [g["gm"] for g in per_round]
        med = statistics.median(gms)
        best = min(per_round, key=lambda g: abs(g["gm"] - med))
        results[p] = {
            "column": column, "unit": unit,
            "gm": statistics.median(gms),
            "gm_all_rounds": gms,
            "cv": (statistics.pstdev(gms) / statistics.mean(gms)) if len(gms) > 1 else 0.0,
            "shapes": best["shapes"], "values": best["values"], "rounds": len(per_round),
        }

    # ---- outputs
    rows = []
    for p in progs:
        if p not in results:
            rows.append((FULL_NAMES[p], PROGRAMS[p][1], "", PROGRAMS[p][2], "FAILED"))
            continue
        r = results[p]
        rows.append((FULL_NAMES[p], r["column"], f"{r['gm']:.2f}", r["unit"], "frozen"))
    with open(outdir / "official-native-baseline.tsv", "w") as f:
        f.write("program\tofficial_native_column\tnative_geomean\tunit\tstatus\n")
        for row in rows:
            f.write("\t".join(str(x) for x in row) + "\n")

    with open(outdir / "native-per-shape.tsv", "w") as f:
        f.write("program\tcolumn\tshape_index\tvalue\tunit\trounds\tcv\n")
        for p, r in results.items():
            for i, v in enumerate(r["values"]):
                f.write(f"{FULL_NAMES[p]}\t{r['column']}\t{i}\t{v:.4f}\t{r['unit']}\t{r['rounds']}\t{r['cv']:.4f}\n")

    info["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    info["results"] = {p: {"gm": r["gm"], "cv": r["cv"], "rounds": r["rounds"]} for p, r in results.items()}
    (outdir / "machine.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))

    print("\n==== baseline ====")
    print(f"{'program':32s}{'column':28s}{'GM':>10s}  {'unit':8s}{'CV':>7s}")
    for p, r in results.items():
        print(f"{FULL_NAMES[p]:32s}{r['column']:28s}{r['gm']:10.2f}  {r['unit']:8s}{r['cv']*100:6.1f}%")
        if r["cv"] > 0.02:
            print(f"  WARN: {FULL_NAMES[p]} round-to-round CV {r['cv']*100:.1f}% > 2%; "
                  f"check load/governor and re-measure")
    print(f"\nwrote {outdir}/official-native-baseline.tsv")

    # ---- compare with a reference baseline (comparability check across machines)
    if args.compare:
        ref = pathlib.Path(args.compare)
        if not ref.exists():
            print(f"WARN: --compare file not found: {ref}")
        else:
            print(f"\n==== compare with {ref} (tolerance +-{args.tolerance*100:.0f}%) ====")
            refmap = {}
            for line in ref.read_text().splitlines()[1:]:
                parts = line.split("\t")
                if len(parts) >= 3 and parts[2]:
                    try:
                        refmap[parts[0]] = float(parts[2])
                    except ValueError:
                        pass
            bad = 0
            for p, r in results.items():
                name = FULL_NAMES[p]
                if name not in refmap:
                    continue
                ratio = r["gm"] / refmap[name]
                flag = "" if abs(ratio - 1) <= args.tolerance else "  <== beyond tolerance"
                if flag:
                    bad += 1
                print(f"{name:32s} now={r['gm']:9.2f}  ref={refmap[name]:9.2f}  ratio={ratio:5.2f}{flag}")
            if bad:
                print(f"\n{bad} program(s) beyond tolerance: this machine is not directly "
                      f"comparable to the reference one. Freeze the baseline measured "
                      f"here, or evaluate on the same machine.")

    if failures:
        print(f"\nWARN: {len(failures)} (program, round) failure(s): {failures}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
