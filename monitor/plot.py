"""Draw the monitoring dashboard from monitor/daily_metrics.csv.

Usage: python -m monitor.plot   ->  docs/monitoring.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Reference palette (light mode): two categorical slots, neutral inks.
ROLLING = "#257de0"  # slot 1, blue
FIXED = "#f47230"  # slot 2, orange
NEUTRAL = "#8a8a8a"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BAND = "#f1f1f1"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold", pad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=9, color=TEXT, fontweight="bold")
    ax.plot([x], [y], "o", color=color, markersize=5)


def weekly(daily: pd.DataFrame) -> pd.DataFrame:
    w = daily.set_index("day").resample("W-SUN").sum(numeric_only=True)
    w = w[w["frauds"] > 0]
    for name in ("fixed", "rolling"):
        w[f"recall_{name}"] = w[f"caught_{name}"] / w["frauds"]
        w[f"precision_{name}"] = w[f"caught_{name}"] / w[f"alerts_{name}"].clip(lower=1)
    return w


def main() -> None:
    daily = pd.read_csv(ROOT / "monitor" / "daily_metrics.csv", parse_dates=["day"])
    summary = json.loads((ROOT / "monitor" / "summary.json").read_text())
    target = summary["target_alert_rate"]
    w = weekly(daily)
    rate = {n: daily[f"alerts_{n}"].rolling(7).sum() / daily["transactions"].rolling(7).sum()
            for n in ("fixed", "rolling")}
    pct = FuncFormatter(lambda v, _: f"{v:.0%}")
    pct2 = FuncFormatter(lambda v, _: f"{v:.2%}")

    fig, axes = plt.subplots(5, 1, figsize=(10, 15), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1, 0.8, 0.8]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    style(ax, "Alert rate, 7-day average (dashed: 0.5% target, shaded: \u00b125%): the fixed threshold runs below target")
    lo, hi = target * 0.75, target * 1.25
    ax.axhspan(lo, hi, color=BAND, zorder=0)
    ax.axhline(target, color=NEUTRAL, linewidth=1, linestyle=(0, (4, 3)))
    for name, color, label in (("rolling", ROLLING, "Rolling threshold"), ("fixed", FIXED, "Fixed threshold")):
        ax.plot(daily["day"], rate[name], color=color, linewidth=2)
        end_label(ax, daily["day"].iloc[-1], rate[name].iloc[-1], label, color)
    ax.yaxis.set_major_formatter(pct2)
    ax.set_ylim(0, max(rate["rolling"].max(), hi) * 1.15)

    for ax, metric, title in ((axes[1], "recall", "Recall by week: share of fraud caught"),
                              (axes[2], "precision",
                               "Precision by week: in December fraud gets rarer and the rolling threshold over-alerts")):
        style(ax, title)
        for name, color, label in (("rolling", ROLLING, "Rolling"), ("fixed", FIXED, "Fixed")):
            ax.plot(w.index, w[f"{metric}_{name}"], color=color, linewidth=2)
            end_label(ax, w.index[-1], w[f"{metric}_{name}"].iloc[-1], label, color)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(pct)

    ax = axes[3]
    style(ax, "Transactions per day")
    ax.bar(daily["day"], daily["transactions"], width=0.8, color=NEUTRAL, linewidth=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))

    ax = axes[4]
    style(ax, "Processing latency per batch of 100, p95 by day")
    ax.plot(daily["day"], daily["batch_ms_p95"], color=NEUTRAL, linewidth=2)
    ax.set_ylim(0, daily["batch_ms_p95"].max() * 1.3)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} ms"))

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for ax in axes:
        ax.set_xlim(daily["day"].iloc[0], daily["day"].iloc[-1] + pd.Timedelta(days=22))

    fixed, rolling = summary["fixed_threshold"], summary["rolling_threshold"]
    fig.suptitle("Fraud stream monitoring, test period (21 Jun \u2013 31 Dec 2020, simulated data)",
                 x=0.06, y=0.99, ha="left", fontsize=13, color=TEXT, fontweight="bold")
    fig.text(0.06, 0.968,
             f"Fixed threshold: alert rate {fixed['alert_rate']:.2%}, recall {fixed['recall']:.1%}, "
             f"precision {fixed['precision']:.1%}.   Rolling 7-day threshold: alert rate "
             f"{rolling['alert_rate']:.2%}, recall {rolling['recall']:.1%}, precision {rolling['precision']:.1%}.",
             fontsize=9.5, color=TEXT_2)
    fig.tight_layout(rect=(0.03, 0, 0.97, 0.958))
    out = ROOT / "docs" / "monitoring.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
