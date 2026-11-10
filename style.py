"""Shared chart style."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, INK, MUTED, BG = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"
JOB_START = "2026-08-12"

def style(ax):
    ax.set_facecolor(BG); ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d0cfca"); ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#e8e7e3", lw=0.8); ax.set_axisbelow(True)
