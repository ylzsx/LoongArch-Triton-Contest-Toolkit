#!/usr/bin/env python3
"""Score one team's evaluation run.

Inputs (a run directory, produced by the evaluation harness):

    <run>/
    ├── basic.xml            pytest junitxml for the basic set
    ├── extended.xml         pytest junitxml for the extended set
    ├── times.json           {"02": 200.3, "05": 250.1, "01": null, ...}
    │                        wall seconds per tutorial; null = did not finish
    └── logs/
        ├── 01-vector-add.log
        ├── 02-fused-softmax.log
        ├── 03-matrix-multiplication.log
        ├── 04-blocked-matmul.log
        ├── 05-layer-norm.log
        └── 06-matrix-vector-multiplication.log

Usage:
    python score.py --run <run> [--out <dir>] [--lists <dir>] [--json]

Scoring (preliminary round, 100 points):

    gate      basic set: every nodeid must be PASSED, otherwise total = 0
    extended  40 * passed / 98
    perf      30 * clamp(S, 0, 1),  S = mean over 17 columns of G_j
    compile   sum of 10 * clamp(T_ref / wall, 0, 1) over tutorials 02 / 05 / 01

G_j per column is the geometric mean over shapes of (team / native) throughput
taken from the tutorial's own tables, so the ratio comes from one execution.
The frozen baseline (official-native-baseline.tsv) is used as a fallback when
the native column is missing from a log.
"""
import argparse
import json
import math
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

# Preliminary-round scoring constants (frozen; see the rules document).
BASIC_TOTAL = 1944   # informational; the gate uses the nodeid list length
EXT_POINTS, EXT_TOTAL = 40.0, 98
PERF_POINTS = 30.0
COMPILE_POINTS_PER_ITEM = 10.0

# programme -> reference wall time on x86 (seconds) and the hard limit
TUTORIALS = {
    "02": {"name": "02-fused-softmax", "t_ref": 96.65, "limit": 900},
    "05": {"name": "05-layer-norm", "t_ref": 97.19, "limit": 900},
    "01": {"name": "01-vector-add", "t_ref": 68.63, "limit": 600},
}

# The 17 scored columns: programme -> (team column names, native column name)
COLUMNS = {
    "01": (["TritonCPU", "TritonCPU (hooks)", "TritonCPUTiled",
            "TritonCPUTiled (hooks)", "TritonCPUTiled (tuned, hooks)",
            "TritonCPUTiled (autotuned, hooks)"], "TorchCPU"),
    "02": (["TritonCPU 1", "TritonCPU"], "TorchCPU (native)"),
    "03": (["TritonCPU 1", "TritonCPU"], "TorchCPU (native)"),
    "04": (["triton-cpu-bb-tb-float32", "triton-cpu-bb-tb-prepack-float32",
            "triton-cpu-float32"], "torch-cpu-native-float32"),
    "05": (["Triton"], "Torch"),
    "06": (["TritonCPU 1", "TritonCPU", "TritonCPU Linear"], "TorchCPU (native)"),
}

LOGS = {
    "01": "01-vector-add.log",
    "02": "02-fused-softmax.log",
    "03": "03-matrix-multiplication.log",
    "04": "04-blocked-matmul.log",
    "05": "05-layer-norm.log",
    "06": "06-matrix-vector-multiplication.log",
}


# --------------------------------------------------------------------- helpers
def norm(name):
    """Strip the unit suffix from a table header cell."""
    return re.sub(r"\s*\((GB/s|GFLOPS)\)\s*$", "", name).strip()


def parse_table(text):
    """Return (header, rows) from a perf_report table, header normalised."""
    header, rows = None, []
    for line in text.splitlines():
        s = line.rstrip()
        if not s.strip():
            continue
        if ("GFLOPS" in s or "GB/s" in s) and re.search(r"\b(size|M|N)\b", s):
            header = [norm(h) for h in re.split(r"\s{2,}", s.strip())]
            continue
        if header and re.match(r"^\s*\d+\s", s):
            try:
                nums = [float(x) for x in s.split()]
            except ValueError:
                continue
            if len(nums) == len(header) + 1:      # pandas row index
                nums = nums[1:]
            if len(nums) == len(header):
                rows.append(nums)
    return header, rows


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else 0.0


def junit_outcomes(path):
    """Return {nodeid: 'passed'|'failed'|'skipped'} from a junit xml.

    pytest writes classname as the dotted module path, e.g.
    "python.test.unit.cpu.test_cpu_annotations", and name as the parametrised
    test name. The nodeid used everywhere else is the slash form with ".py".
    """
    out = {}
    if not path.exists():
        return out
    for tc in ET.parse(path).getroot().iter("testcase"):
        cls = (tc.get("classname") or "").replace(".", "/")
        nid = f"{cls}.py::{tc.get('name') or ''}"
        if tc.find("failure") is not None or tc.find("error") is not None:
            out[nid] = "failed"
        elif tc.find("skipped") is not None:
            out[nid] = "skipped"
        else:
            out[nid] = "passed"
    return out


def load_nodeids(list_dir, name):
    p = pathlib.Path(list_dir) / name
    if not p.exists():
        raise SystemExit(f"missing nodeid list: {p}")
    ids = [line.strip() for line in p.read_text().splitlines() if line.strip()]
    bad = [i for i in ids if "::" in i and not i.split("::")[0].endswith(".py")]
    if bad:
        raise SystemExit(f"{p}: {len(bad)} nodeid(s) are not in path form, e.g. {bad[0]}")
    return ids


def load_baseline(path):
    """program -> native geomean, from official-native-baseline.tsv."""
    out = {}
    if not path or not path.exists():
        return out
    for line in path.read_text().splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2]:
            out[parts[0].split("-")[0]] = float(parts[2])
    return out


# ------------------------------------------------------------------- scoring
def score_gate(basic_xml, basic_ids):
    outcomes = junit_outcomes(basic_xml)
    passed = [n for n in basic_ids if outcomes.get(n) == "passed"]
    missing = [n for n in basic_ids if n not in outcomes]
    not_passed = [n for n in basic_ids if n in outcomes and outcomes[n] != "passed"]
    ok = len(passed) == len(basic_ids)
    return {
        "ok": ok,
        "total": len(basic_ids),
        "passed": len(passed),
        "missing": len(missing),
        "not_passed": len(not_passed),
        "first_missing": missing[:5],
        "first_not_passed": not_passed[:5],
    }


def score_extended(ext_xml, claimed, total_items=EXT_TOTAL):
    """Only the declared items can score; the denominator stays the full list,
    so declaring fewer items can only lower the ceiling."""
    outcomes = junit_outcomes(ext_xml)
    passed = sum(1 for n in claimed if outcomes.get(n) == "passed")
    return {
        "total": total_items,
        "declared": len(claimed),
        "passed": passed,
        "points": EXT_POINTS * passed / total_items,
        "per_item": EXT_POINTS / total_items,
    }


def score_perf(run_dir, baseline, times):
    """Return per-column detail and S."""
    # A tutorial that did not finish within its limit contributes nothing: both
    # its compile-time item and all of its performance columns score 0.
    timed_out = {p for p, spec in TUTORIALS.items()
                 if times.get(p) is None or times.get(p) > spec["limit"]}
    detail, ratios = [], []
    for prog, (team_cols, native_col) in COLUMNS.items():
        if prog in timed_out:
            for col in team_cols:
                ratios.append(0.0)
                detail.append({"programme": prog, "column": col, "G": 0.0,
                               "source": "timeout"})
            continue
        log = run_dir / "logs" / LOGS[prog]
        text = log.read_text(errors="ignore") if log.exists() else ""
        header, rows = parse_table(text)
        row = {}
        if header:
            for i, h in enumerate(header):
                if h in team_cols or h == native_col:
                    row[h] = [r[i] for r in rows]
        native = row.get(native_col)
        for col in team_cols:
            team = row.get(col)
            if team and prog in baseline:
                # Preferred: frozen native geometric mean (stable, one number
                # measured with three rounds when the baseline was frozen).
                g, src = geomean(team) / baseline[prog], "frozen-baseline"
            elif native and team and len(native) == len(team):
                # Fallback: the native column of this very run.
                g = geomean([t / n if n else 0.0 for t, n in zip(team, native)])
                src = "in-run"
            else:
                g, src = 0.0, "missing"
            ratios.append(g)
            detail.append({"programme": prog, "column": col, "G": g, "source": src})
    s = sum(ratios) / len(ratios) if ratios else 0.0
    return s, detail


def score_compile(times):
    detail, total = [], 0.0
    for prog, spec in TUTORIALS.items():
        wall = times.get(prog)
        if wall is None or wall > spec["limit"]:
            pts, rate = 0.0, 0.0
            note = "timeout/missing"
        else:
            rate = min(1.0, spec["t_ref"] / wall) if wall > 0 else 1.0
            pts = COMPILE_POINTS_PER_ITEM * rate
            note = "ok"
        total += pts
        detail.append({"programme": prog, "wall": wall, "t_ref": spec["t_ref"],
                       "limit": spec["limit"], "rate": rate, "points": pts, "note": note})
    return total, detail


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory with the inputs above")
    ap.add_argument("--lists", default=str(pathlib.Path(__file__).resolve().parents[1] / "lists"))
    ap.add_argument("--baseline", required=True,
                    help="official-native-baseline.tsv (frozen N_c; required so results are reproducible)")
    ap.add_argument("--claim", required=True,
                    help="declared extended list (empty file = nothing declared)")
    ap.add_argument("--out", default="", help="write score.json / score.md here")
    args = ap.parse_args()

    run_dir = pathlib.Path(args.run)
    basic_ids = load_nodeids(args.lists, "basic.nodeids.txt")
    ext_ids = load_nodeids(args.lists, "extended.nodeids.txt")

    times = {}
    tp = run_dir / "times.json"
    if tp.exists():
        times = json.loads(tp.read_text())

    gate = score_gate(run_dir / "basic.xml", basic_ids)

    claim_path = pathlib.Path(args.claim)
    if not claim_path.exists():
        raise SystemExit(f"claim list not found: {claim_path}")
    claimed = [l.strip() for l in claim_path.read_text().splitlines() if l.strip()]
    unknown = sorted(set(claimed) - set(ext_ids))
    if unknown:
        raise SystemExit(f"claimed nodeid(s) not in the extended list: {unknown[:3]}")
    ext = score_extended(run_dir / "extended.xml", claimed, len(ext_ids))
    baseline = load_baseline(pathlib.Path(args.baseline))
    if not baseline:
        raise SystemExit(f"no N_c found in {args.baseline}")
    s, perf_detail = score_perf(run_dir, baseline, times)
    perf_pts = PERF_POINTS * max(0.0, min(1.0, s))
    comp_pts, comp_detail = score_compile(times)

    total = 0.0 if not gate["ok"] else ext["points"] + perf_pts + comp_pts

    result = {
        "gate": gate,
        "extended": ext,
        "perf": {"S": s, "points": perf_pts, "columns": perf_detail},
        "compile": {"points": comp_pts, "items": comp_detail},
        "total": total,
    }

    print(f"gate      : {'PASS' if gate['ok'] else 'FAIL'} "
          f"({gate['passed']}/{gate['total']} passed, {gate['missing']} missing, "
          f"{gate['not_passed']} not passed)")
    print(f"extended  : declared {ext['declared']}, passed {ext['passed']}/{ext['total']}"
          f" -> {ext['points']:.2f} / {EXT_POINTS:.0f}")
    print(f"perf      : S={s:.3f} -> {perf_pts:.2f} / {PERF_POINTS:.0f}")
    for d in perf_detail:
        print(f"            {d['programme']} {d['column']:<34s} G={d['G']:.3f} ({d['source']})")
    print(f"compile   : {comp_pts:.2f} / {COMPILE_POINTS_PER_ITEM * len(TUTORIALS):.0f}")
    for d in comp_detail:
        wall = "n/a" if d["wall"] is None else f"{d['wall']:.1f}s"
        print(f"            {d['programme']} wall={wall:<10s} rate={d['rate']:.2f} -> {d['points']:.1f} ({d['note']})")
    print(f"TOTAL     : {total:.2f} / 100"
          + ("" if gate["ok"] else "   (gate failed -> 0)"))

    if args.out:
        out = pathlib.Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "score.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        (out / "score.md").write_text(render_md(result))
        print(f"written: {out}/score.json, {out}/score.md")
    return 0


def render_md(r):
    g, e, p, c = r["gate"], r["extended"], r["perf"], r["compile"]
    lines = ["# 初赛评分结果", "",
             "| 分项 | 结果 | 得分 |", "|---|---|---:|",
             f"| 门槛 | {'通过' if g['ok'] else '未通过'}（{g['passed']}/{g['total']}） | {'—' if g['ok'] else '0'} |",
             f"| 扩展集 | 声明 {e['declared']} 项，通过 {e['passed']}/{e['total']} | {e['points']:.2f} / 40 |",
             f"| 性能 | S = {p['S']:.3f} | {p['points']:.2f} / 30 |",
             f"| 编译期 | 见下表 | {c['points']:.2f} / 30 |",
             f"| **合计** | | **{r['total']:.2f} / 100** |",
             "", "## 性能逐列", "", "| 程序 | 列 | G_j | 数据来源 |", "|---|---|---:|---|"]
    for d in p["columns"]:
        lines.append(f"| {d['programme']} | {d['column']} | {d['G']:.3f} | {d['source']} |")
    lines += ["", "## 编译期", "", "| 程序 | 实测 | 参考 | 时限 | 得分率 | 得分 |", "|---|---:|---:|---:|---:|---:|"]
    for d in c["items"]:
        wall = "超时/缺失" if d["wall"] is None else f"{d['wall']:.1f}s"
        lines.append(f"| {d['programme']} | {wall} | {d['t_ref']:.2f}s | {d['limit']}s | {d['rate']:.2f} | {d['points']:.1f} |")
    if not g["ok"]:
        lines += ["", "> 门槛未通过，总分记 0。", "",
                  f"> 缺失 {g['missing']} 项，未通过 {g['not_passed']} 项。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
