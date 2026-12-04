#!/usr/bin/env python3
"""Draw the README figures from the README leaderboard tables.

    python scripts/build_figures.py

Writes docs/img/disfluency_profile_{light,dark}.png and docs/img/social_preview.png.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"

THEMES = {
    "light": {"bg": "#ffffff", "ink": "#0a1650", "ink2": "#454c6b", "ink3": "#6f7694",
              "cell0": "#f1f3fb", "cell1": "#2238d8", "on_light": "#0a1650", "on_dark": "#ffffff"},
    "dark": {"bg": "#0d1117", "ink": "#eef0fa", "ink2": "#b9bfd6", "ink3": "#8c93ad",
             "cell0": "#151a2c", "cell1": "#7f8bff", "on_light": "#0a1020", "on_dark": "#dfe3f7"},
}
OWN = ("CrisperWhisper",)


def short(name: str) -> str:
    name = re.sub(r" †.*$", "", name)
    prompt = re.search(r"Prompt (\d)", name)
    name = re.sub(r"\s*\([^)]*\)", "", name).replace("NVIDIA ", "")
    return name + (f" (prompt {prompt.group(1)})" if prompt else "")


def read_tables(readme: Path) -> Dict[str, List[Dict]]:
    """Leaderboard rows per language, keyed by the first word of each <summary>."""
    out: Dict[str, List[Dict]] = {}
    language = None
    for line in readme.read_text(encoding="utf-8").splitlines():
        m = re.match(r"<summary><b>\W*(\w+):", line)
        if m:
            language = m.group(1).lower()
        elif line.startswith("</details>"):
            language = None
        row = re.match(r"\| (\d+) \| (.+?) \| ([\d. |]+)\|$", line)
        if language and row:
            v = [float(x) for x in row.group(3).split("|") if x.strip()]
            out.setdefault(language, []).append({
                "system": row.group(2), "disfluency": v[0], "filler": v[1], "sound": v[2],
                "cutoff": v[3], "rep": v[4], "vwer": v[5]})
    return out


def _mix(c0: str, c1: str, x: float) -> str:
    a = [int(c0[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(u + (v - u) * x):02x}" for u, v in zip(a, b))


def heatmap(rows: List[Dict], path: Path, theme: str, title: str, figsize=(8.6, 6.6),
            dpi: float = 200, top: int = 0) -> None:
    """One row per system, one coloured cell per score (darker = more found)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    t = THEMES[theme]
    rows = sorted(rows, key=lambda r: -r["disfluency"])
    if top:
        rows = rows[:top]
    cols = [("disfluency", "Disfluency F1"), ("filler", "Fillers"), ("sound", "Vocal sounds"),
            ("cutoff", "Cut-off words"), ("rep", "Repetitions")]
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["DM Sans", "DejaVu Sans"],
                         "figure.facecolor": t["bg"], "savefig.facecolor": t["bg"]}):
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        n = len(rows)
        x0, cw, gap = 4.3, 1.0, 0.08          # label column width, cell width, cell gap
        xs = [x0 + (0.25 if i else 0) + i * (cw + gap) for i in range(len(cols))]
        xw = xs[-1] + cw + gap + 0.15         # vWER column
        ax.set_xlim(0, xw + 0.95)
        ax.set_ylim(n + 0.3, -2.3)
        ax.text(0.15, -1.75, title, fontsize=11, fontweight="bold", color=t["ink"], va="center")
        ax.text(0.15, -1.05, "Share of each kind of disfluency a system finds (F1, %). "
                "Stronger colour is better.", fontsize=8, color=t["ink3"], va="center")
        for x, (_, label) in zip(xs, cols):
            ax.text(x + cw / 2, -0.3, label, fontsize=7.6, color=t["ink2"], ha="center",
                    va="center", fontweight="bold" if label == "Disfluency F1" else "normal")
        ax.text(xw + 0.4, -0.3, "vWER", fontsize=7.6, color=t["ink2"], ha="center", va="center")
        for i, r in enumerate(rows):
            own = r["system"].startswith(OWN)
            ax.text(x0 - 0.2, i + 0.5, short(r["system"]), fontsize=8, ha="right", va="center",
                    color=t["ink"], fontweight="bold" if own else "normal")
            ax.text(0.15, i + 0.5, str(i + 1), fontsize=7.5, color=t["ink3"], va="center")
            for x, (key, _) in zip(xs, cols):
                v = r[key] / 100
                ax.add_patch(FancyBboxPatch((x, i + 0.06), cw, 0.88, linewidth=0,
                                            boxstyle="round,pad=0,rounding_size=0.08",
                                            facecolor=_mix(t["cell0"], t["cell1"], v)))
                dark_text = (v < 0.55) if theme == "light" else (v > 0.6)
                ax.text(x + cw / 2, i + 0.5, f"{r[key]:.1f}", fontsize=8, ha="center",
                        va="center", color=t["on_light"] if dark_text else t["on_dark"],
                        fontweight="bold" if key == "disfluency" else "normal")
            ax.text(xw + 0.4, i + 0.5, f"{r['vwer']:.1f}", fontsize=8, ha="center", va="center",
                    color=t["ink2"])
        fig.savefig(path)
        plt.close(fig)


def main() -> None:
    rows = read_tables(ROOT / "README.md")["english"]
    IMG.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        heatmap(rows, IMG / f"disfluency_profile_{theme}.png", theme,
                "What each system keeps of the actual speech, English")
    # 1280 x 640 image for the repository's social preview (Settings > Social preview).
    heatmap(rows, IMG / "social_preview.png", "light",
            "Nyra Verbatim Speech Benchmark: what ASR systems keep of the actual speech",
            figsize=(9.6, 4.8), dpi=1280 / 9.6, top=10)


if __name__ == "__main__":
    main()
