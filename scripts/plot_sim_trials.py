#!/usr/bin/env python3
"""Figure for the README: simulated trajectories and final errors. SIMULATION RESULTS.

    python3 scripts/plot_sim_trials.py     # reads results/sim/trials_*.csv, re-runs 15 logged episodes per mode
"""
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _paths
from minicar_core.policy import PolicyProposer
from minicar_core.sim import DiffDriveSim
from minicar_core.trials import ControllerProposer, EpisodeConfig, run_episode, sample_start

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1-2 (validated default palette)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
cfg = EpisodeConfig()
for mode, color in (("controller", BLUE), ("policy", ORANGE)):
    for i in range(15):
        rng = np.random.default_rng(1000 + i)
        sim = DiffDriveSim(seed=1000 + i)
        prop = PolicyProposer() if mode == "policy" else ControllerProposer()
        log = []
        run_episode(sim, prop, sample_start(rng), cfg, i, log=log)
        xy = np.array([[r["x"], r["y"]] for r in log])
        a1.plot(xy[:, 0], xy[:, 1], color=color, lw=1.4, alpha=0.6, solid_capstyle="round")
        a1.plot(xy[0, 0], xy[0, 1], "o", ms=4, color=color)
a1.plot([0, 0], [-0.3, 0.3], color=INK, lw=4, solid_capstyle="butt")
a1.text(0.03, 0.32, "tag (on wall)", color=INK, fontsize=9)
a1.plot(0.5, 0, marker="x", ms=10, mew=2, color=INK)
a1.text(0.22, 0.07, "goal", color=INK, fontsize=9)
a1.text(1.62, 0.52, "analytic controller", color=INK, fontsize=9)
a1.plot([1.55, 1.6], [0.535, 0.535], color=BLUE, lw=2)
a1.text(1.62, 0.44, "learned policy", color=INK, fontsize=9)
a1.plot([1.55, 1.6], [0.455, 0.455], color=ORANGE, lw=2)
a1.set_aspect("equal")
a1.set_xlim(-0.05, 2.0)
a1.set_ylim(-0.6, 0.62)
a1.set_xlabel("x in tag ground frame (m)")
a1.set_ylabel("y (m)")
a1.grid(color=GRID, lw=0.8)
a1.set_title("Simulated approaches (15 per mode, ground truth)", loc="left", color=INK, fontsize=11)

tol = cfg.controller.pos_tol * 1e3
th = np.linspace(0, 2 * math.pi, 200)
a2.plot(tol * np.cos(th), tol * np.sin(th), color=INK2, lw=1, ls="--")
a2.text(tol * 0.72, tol * 0.78, f"{tol:.0f} mm tolerance", color=INK2, fontsize=9)
for mode, color, mk in (("controller", BLUE, "o"), ("policy", ORANGE, "s")):
    p = os.path.join(_paths.RESULTS, "sim", f"trials_{mode}.csv")
    R = list(csv.DictReader(open(p)))
    al = np.array([float(r["along_err_mm"]) for r in R])
    la = np.array([float(r["lateral_err_mm"]) for r in R])
    a2.scatter(la, al, s=34, marker=mk, color=color, edgecolor="white", linewidth=1.2,
               label=f"{mode} (n={len(R)})", zorder=3)
a2.axhline(0, color=GRID, lw=0.8, zorder=0)
a2.axvline(0, color=GRID, lw=0.8, zorder=0)
a2.set_aspect("equal")
a2.set_xlim(-25, 25)
a2.set_ylim(-25, 25)
a2.set_xlabel("lateral error (mm, + = car's left)")
a2.set_ylabel("along-heading error (mm, + = past goal)")
a2.legend(frameon=False, loc="upper left", fontsize=9)
a2.set_title("Final position error vs goal", loc="left", color=INK, fontsize=11)
fig.text(0.01, 0.01, "SIMULATION results (rendered camera, simulated drivetrain). scripts/plot_sim_trials.py",
         color=INK2, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = os.path.join(_paths.ROOT, "docs", "sim_trials.png")
fig.savefig(out, dpi=150)
print("wrote", out)
