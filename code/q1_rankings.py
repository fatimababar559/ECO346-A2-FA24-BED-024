"""
Question 1: Ranking the world three ways (Ch. 5: ranking and composite indices)
Generates Figure 1 (`figures/fig1_rankings.svg`) and reports focus-country ranks.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from common import (
    COUNTRY_COLORS,
    COUNTRY_LABELS,
    FIGURES_DIR,
    FOCUS_COUNTRY,
    SIX_COUNTRIES,
    load_cross_section,
    repel_positions,
    set_plot_style,
)


def make_figure_1(
    cs: pd.DataFrame | None = None,
    preview_dir: Path | None = None,
) -> pd.DataFrame:
    set_plot_style()
    if cs is None:
        cs = load_cross_section()

    sub = cs.loc[SIX_COUNTRIES].copy()

    fig, ax = plt.subplots(figsize=(9.6, 6.8))

    x_positions = [0.0, 1.0, 2.0]
    col_titles = [
        "I1: Arithmetic Mean\n(5 core indicators)",
        "I2: Geometric Mean\n(5 core indicators)",
        "I3: Arithmetic Mean\n(5 core + Women's LFP)",
    ]

    for x in x_positions:
        ax.axvline(x, color="#E2E8F0", linewidth=1.4, zorder=1)

    for r in [1, 25, 50, 75, 100, 125, 137]:
        ax.axhline(r, color="#F1F5F9", linewidth=0.8, linestyle="--", zorder=0)

    # Collision-free vertical label positions
    left_y = repel_positions(sub["rank_I1"].to_dict(), min_gap=6.6)
    mid_y = repel_positions(sub["rank_I2"].to_dict(), min_gap=6.8)
    right_y = repel_positions(sub["rank_I3"].to_dict(), min_gap=6.6)

    for iso in SIX_COUNTRIES:
        row = sub.loc[iso]
        ranks = [int(row["rank_I1"]), int(row["rank_I2"]), int(row["rank_I3"])]
        color = COUNTRY_COLORS[iso]
        is_focus = iso == FOCUS_COUNTRY
        lw = 3.0 if is_focus else 2.0
        ms = 8.0 if is_focus else 6.5
        weight = "bold" if is_focus else "normal"
        name = COUNTRY_LABELS[iso] + (" (Focus)" if is_focus else "")

        ax.plot(
            x_positions,
            ranks,
            color=color,
            linewidth=lw,
            marker="o",
            markersize=ms,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=1.2,
            zorder=4 if is_focus else 3,
        )

        # Left label (I1)
        ly = left_y[iso]
        if abs(ly - ranks[0]) > 0.6:
            ax.plot([-0.03, -0.09], [ranks[0], ly], color=color, lw=0.8, alpha=0.65)
        ax.text(
            -0.10,
            ly,
            f"{name}  #{ranks[0]}",
            ha="right",
            va="center",
            fontsize=10.0 if is_focus else 9.5,
            fontweight=weight,
            color=color,
        )

        # Middle rank badge (I2)
        my = mid_y[iso]
        ax.text(
            1.0,
            my,
            f"#{ranks[1]}",
            ha="center",
            va="center",
            fontsize=9.1,
            fontweight=weight,
            color=color,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": color,
                "linewidth": 1.1 if is_focus else 0.8,
            },
            zorder=5,
        )

        # Right label (I3)
        ry = right_y[iso]
        if abs(ry - ranks[2]) > 0.6:
            ax.plot([2.03, 2.09], [ranks[2], ry], color=color, lw=0.8, alpha=0.65)
        delta_13 = ranks[0] - ranks[2]
        shift_str = f"({delta_13:+d})" if delta_13 != 0 else "(0)"
        ax.text(
            2.10,
            ry,
            f"#{ranks[2]}  {COUNTRY_LABELS[iso]} {shift_str}",
            ha="left",
            va="center",
            fontsize=10.0 if is_focus else 9.5,
            fontweight=weight,
            color=color,
        )

    ax.set_ylim(144, -6)
    ax.set_xlim(-0.92, 3.05)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(col_titles, fontsize=10.3, fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=8)

    ax.set_yticks([1, 25, 50, 75, 100, 125, 137])
    ax.set_yticklabels(["Rank 1\n(Top)", "25", "50", "75", "100", "125", "137\n(Bottom)"])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")

    fig.suptitle(
        "Ranking Six Countries Three Ways: Indicator Choice Outweighs Formula Choice",
        fontsize=12.6,
        fontweight="bold",
        x=0.03,
        y=0.982,
        ha="left",
    )
    fig.text(
        0.03,
        0.924,
        "World ranks across 137 countries (1 = highest). Parentheses on the right show net rank change from I1 to I3 (+ = improved).",
        fontsize=9.5,
        color="#475569",
    )
    fig.text(
        0.03,
        0.015,
        "Source: World Bank WDI (latest value 2019–2024, N = 137 countries). Focus country: Algeria (DZA); benchmark: Pakistan (PAK).",
        fontsize=8.5,
        color="#64748B",
    )

    plt.tight_layout(rect=[0.01, 0.04, 0.99, 0.91])
    fig.savefig(FIGURES_DIR / "fig1_rankings.svg", format="svg")
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig1_rankings.png", dpi=160)
    plt.close(fig)
    return sub


if __name__ == "__main__":
    sub_df = make_figure_1()
    focus = sub_df.loc[FOCUS_COUNTRY]
    print("Saved figures/fig1_rankings.svg")
    print(
        f"Focus country ({COUNTRY_LABELS[FOCUS_COUNTRY]}) world ranks: "
        f"I1 = {focus['rank_I1']}, I2 = {focus['rank_I2']}, I3 = {focus['rank_I3']}"
    )
