#!/usr/bin/env python3
"""Render the README result tables from files in results/ (never typed by hand).

    python3 scripts/update_readme.py                       # simulation tables from results/sim/*
    python3 scripts/update_readme.py --real trials_out/<run>/trials.csv [--real <more.csv> ...]

The simulation block sits between SIM_RESULTS markers; the real-car block between
REAL_RESULTS markers. Real-car rows come only from trial-runner CSVs whose
`source` column is "real"; anything else is rejected.
"""
import argparse
import csv
import datetime
import json
import os
import re
import sys

import numpy as np

import _paths

ROOT = _paths.ROOT
SIM = os.path.join(ROOT, "results", "sim")
REAL_DIR = os.path.join(ROOT, "results", "real")


def load(name):
    p = os.path.join(SIM, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f1(x):
    return "—" if x is None else f"{x:.1f}"


def f2(x):
    return "—" if x is None else f"{x:.2f}"


def trials_row(label, s, cmd):
    if not s:
        return None
    if "pos_err_mm" in s:  # batch simulator summary
        pe, ye, rate = s["pos_err_mm"], s["yaw_err_deg"], s["within_tolerance_rate"]
    else:  # ROS trial-runner summary
        pe, ye, rate = s["true_pos_err_mm"], s["true_yaw_err_deg"], s["true_within_tolerance_rate"]
    return (f"| {label} | {s['n']} | {100 * s['declared_success_rate']:.0f}% | {100 * rate:.0f}% | "
            f"{f1(pe['median'])} / {f1(pe['p95'])} / {f1(pe['max'])} | "
            f"{f2(ye['median'])} / {f2(ye['p95'])} / {f2(ye['max'])} | `{cmd}` |")


def sim_block():
    L = []
    tc, tp = load("trials_controller.json"), load("trials_policy.json")
    te = load("trials_controller_ext_err.json")
    rc, rp = load("ros_trials_controller/summary.json"), load("ros_trials_policy/summary.json")
    tol = (tc or tp or {}).get("tolerance_mm", 20), (tc or tp or {}).get("tolerance_deg", 2)
    L += [
        f"**Drive-to-pose, simulation.** Goal (0.5 m, 0, 180°) in the tag ground frame; tolerance "
        f"{tol[0]:.0f} mm / {tol[1]:.0f}°. Start 0.9–1.8 m from the tag, ±0.45 m lateral, heading ±20° off the "
        "tag bearing. Error = simulator ground truth vs goal after the car stops. "
        "\"Declared\" = the stack's own goal check; \"true\" = ground truth inside the tolerance.",
        "",
        "| run (simulation) | N | declared reached | true within tol. | position error mm (median / p95 / max) "
        "| heading error ° (median / p95 / max) | reproduce |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, s in [
        ("batch sim, analytic controller", tc), ("batch sim, learned policy", tp),
        ("ROS 2 graph, analytic controller", rc), ("ROS 2 graph, learned policy", rp),
        ("batch sim, controller, extrinsics off by 10 mm / 0.5°", te),
    ]:
        r = trials_row(label, s, s.get("command", "") if s else "")
        if r:
            L.append(r)
    L.append("")
    tag = load("tag_pose.json")
    if tag:
        L += ["**AprilTag 6-DoF pose, simulation** (0.12 m tag36h11, 640×480, 70° HFOV, distortion, noise; "
              f"{tag['per_bin'][0]['views']} random views per bin) — `{tag['command']}`", "",
              "| camera–tag distance | detected | translation error mm (median / p95) | rotation error ° (median / p95) |",
              "|---|---|---|---|"]
        for b in tag["per_bin"]:
            L.append(f"| {b['range_m'][0]:.1f}–{b['range_m'][1]:.1f} m | {b['detected']}/{b['views']} | "
                     f"{f1(b['trans_mm_median'])} / {f1(b['trans_mm_p95'])} | "
                     f"{f2(b['rot_deg_median'])} / {f2(b['rot_deg_p95'])} |")
        L.append("")
    he = load("handeye.json")
    intr = load("intrinsics.json")
    if he or intr:
        L += ["**Calibration, simulation** (synthetic data with known ground truth)", "",
              "| quantity | result | reproduce |", "|---|---|---|"]
    if intr:
        m = intr["mean_abs"]
        rms = np.mean([r["rms_px"] for r in intr["runs"]])
        L.append(f"| intrinsics: mean abs. error fx / fy / cx / cy ({len(intr['runs'])} runs × "
                 f"{intr['views_per_run']} views; fx = {intr['true_fx']:.1f} px) | {f2(m['fx_err_px'])} / "
                 f"{f2(m['fy_err_px'])} / {f2(m['cx_err_px'])} / {f2(m['cy_err_px'])} px; reprojection RMS "
                 f"{rms:.2f} px | `{intr['command']}` |")
    if he:
        s = he["summary"]
        n = s["ba_trans_mm"]["runs"]
        L.append(f"| camera→base, bundle adjustment ({n} runs × 20 stations, odometry noise 3 mm / 0.3° per move): "
                 f"error median / p95 | {f1(s['ba_trans_mm']['median'])} / {f1(s['ba_trans_mm']['p95'])} mm, "
                 f"{f2(s['ba_rot_deg']['median'])} / {f2(s['ba_rot_deg']['p95'])}° | `{he['command']}` |")
        L.append(f"| camera→base, **reported residual**: tag-corner reprojection RMS (median / p95); station "
                 f"consistency | {f2(s['ba_rms_px']['median'])} / {f2(s['ba_rms_px']['p95'])} px; "
                 f"{f1(s['ba_consistency_mm']['median'])} mm | same |")
        L.append(f"| camera→base, same solver with odometry taken as exact | {f1(s['fixed_trans_mm']['median'])} / "
                 f"{f1(s['fixed_trans_mm']['p95'])} mm | same |")
        park = s["park_trans_mm"]
        tsai = s["tsai_trans_mm"]
        L.append(f"| classic AX=XB (OpenCV) on the same planar data: Park / Tsai | Park: NaN in "
                 f"{park['failed_nan']}/{park['runs']} runs; Tsai: {f1(tsai['median'])} mm, "
                 f"{f1(s['tsai_rot_deg']['median'])}° median (degenerate) | same |")
        L.append("")
    sf = load("safety.json")
    if sf:
        v = sf["violations"]
        L += [f"**Safety floor.** {sf['streams']} fuzzed command streams ({sf['ticks']:,} ticks: uniform, huge, "
              "NaN/inf, bang-bang, and the learned policy fed garbage observations), with random e-stops and "
              f"standoff ranges: **{sum(v.values())} limit violations** "
              f"({', '.join(f'{k} {n}' for k, n in v.items())}). `{sf['command']}`", ""]
    L.append(f"_Generated by `python3 scripts/update_readme.py` from `results/sim/` on "
             f"{datetime.date.today().isoformat()}. All numbers in this block are simulation results._")
    return "\n".join(L)


def real_block(csvs):
    head = ("| run (REAL CAR) | date | N | declared reached | measured position error mm (median / p95 / max) "
            "| measured heading error ° (median / p95 / max) | self-estimated position error mm (median / max) |\n"
            "|---|---|---|---|---|---|---|")
    if not csvs:
        return (head + "\n| _not yet run: see \"Running the real-car trials\"_ | | | | | | |\n\n"
                "_This table is filled only by `scripts/update_readme.py --real <trials.csv>` from trial-runner "
                "output whose `source` is `real`._")
    rows = []
    for p in csvs:
        R = list(csv.DictReader(open(p)))
        if not R or any(r["source"] != "real" for r in R):
            sys.exit(f"{p}: not a real-car trial file (source != real); refusing")

        def st(key):
            a = np.array([float(r[key]) for r in R if r[key] not in ("", "nan") and np.isfinite(float(r[key]))])
            return None if a.size == 0 else (np.median(a), np.percentile(a, 95), a.max())

        mp, my, ep = st("meas_pos_err_mm"), st("meas_yaw_err_deg"), st("est_pos_err_mm")
        ok = np.mean([r["success"] == "True" for r in R])
        date = datetime.date.fromtimestamp(os.path.getmtime(p)).isoformat()
        in_store = os.path.dirname(os.path.abspath(p)) == os.path.abspath(REAL_DIR)
        label = os.path.splitext(os.path.basename(p))[0] if in_store else os.path.basename(os.path.dirname(p))
        fmt = lambda t, f: " / ".join(f(x) for x in t) if t else "not measured"  # noqa: E731
        rows.append(f"| {R[0]['mode']} ({label}) | {date} | {len(R)} | "
                    f"{100 * ok:.0f}% | {fmt(mp, f1)} | {fmt(my, f2)} | "
                    f"{(f1(ep[0]) + ' / ' + f1(ep[2])) if ep else '—'} |")
        os.makedirs(REAL_DIR, exist_ok=True)
        dst = os.path.join(REAL_DIR, label + ".csv")
        if os.path.abspath(p) != os.path.abspath(dst):
            open(dst, "w").write(open(p).read())
    return head + "\n" + "\n".join(rows) + ("\n\n_Rows generated by `scripts/update_readme.py --real` from "
                                           "`results/real/*.csv` (copied from the trial runner's output)._")


def replace(text, name, body):
    pat = re.compile(rf"(<!-- {name}:BEGIN -->\n).*?(<!-- {name}:END -->)", re.S)
    if not pat.search(text):
        sys.exit(f"README has no {name} markers")
    return pat.sub(lambda m: m.group(1) + body.rstrip("\n") + "\n" + m.group(2), text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="append", default=[], help="real-car trials.csv (repeatable)")
    ap.add_argument("--readme", default=os.path.join(ROOT, "README.md"))
    a = ap.parse_args()
    text = open(a.readme).read()
    text = replace(text, "SIM_RESULTS", sim_block())
    real = a.real
    if not real and os.path.isdir(REAL_DIR):
        real = sorted(os.path.join(REAL_DIR, f) for f in os.listdir(REAL_DIR) if f.endswith(".csv"))
    text = replace(text, "REAL_RESULTS", real_block(real))
    open(a.readme, "w").write(text)
    print(f"updated {a.readme}")


if __name__ == "__main__":
    main()
