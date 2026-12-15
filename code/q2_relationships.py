"""
Question 2: How the indicators move together, and where your countries break the pattern
Generates Figure 2a (`figures/fig2a_heatmap.svg`) and Figure 2b (`figures/fig2b_profiles.svg`).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from common import (
    COUNTRY_COLORS,
    COUNTRY_LABELS,
    FIGURES_DIR,
    FOCUS_COUNTRY,
    INDICATOR_LABELS,
    INDICATORS_8,
    SCORE_LABELS,
    load_cross_section,
    set_plot_style,
)


def make_figure_2a(
    cs: pd.DataFrame | None = None,
    preview_dir: Path | None = None,
) -> tuple[pd.DataFrame, str]:
    set_plot_style()
    if cs is None:
        cs = load_cross_section()

    df_corr = cs[INDICATORS_8].copy()
    df_corr["gdppc_ppp"] = np.log(df_corr["gdppc_ppp"])
    spearman = df_corr.corr(method="spearman")

    # Reorder rows and columns via hierarchical clustering on distance (1 - r_s)
    dist_matrix = np.clip(1.0 - spearman.to_numpy(), 0.0, None)
    np.fill_diagonal(dist_matrix, 0.0)
    Z = linkage(squareform(dist_matrix, checks=False), method="average")
    ordered_idx = leaves_list(Z)[::-1]
    ordered_cols = [INDICATORS_8[i] for i in ordered_idx]
    corr_ordered = spearman.loc[ordered_cols, ordered_cols]

    mean_abs = (spearman.abs().sum(axis=1) - 1.0) / (len(INDICATORS_8) - 1)
    least_corr = str(mean_abs.idxmin())

    fig, ax = plt.subplots(figsize=(8.8, 7.4))
    im = ax.imshow(
        corr_ordered.to_numpy(),
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        aspect="equal",
    )

    labels = [INDICATOR_LABELS[c] for c in ordered_cols]
    n = len(ordered_cols)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=9.6)
    ax.set_yticklabels(labels, fontsize=9.6)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    vals = corr_ordered.to_numpy()
    for i in range(n):
        for j in range(n):
            v = vals[i, j]
            txt_color = "white" if abs(v) >= 0.55 else "#1E293B"
            weight = (
                "bold"
                if ordered_cols[i] == "lfp_female" or ordered_cols[j] == "lfp_female"
                else "normal"
            )
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.3,
                fontweight=weight,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.set_label("Spearman rank correlation ($r_s$)", fontsize=10)
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cbar.outline.set_visible(False)

    fig.suptitle(
        "Spearman Rank Correlations Across 137 Countries (Clustered Order)",
        fontsize=12.6,
        fontweight="bold",
        x=0.03,
        y=0.982,
        ha="left",
    )
    fig.text(
        0.03,
        0.925,
        "Women's LFP sits near zero, separating the positive socioeconomic block from fertility and child mortality.",
        fontsize=9.4,
        color="#475569",
    )
    fig.text(
        0.03,
        0.012,
        "Source: World Bank WDI (2019–2024 latest, N = 137). GDP per capita entered in natural logs; diverging palette centered on 0.",
        fontsize=8.4,
        color="#64748B",
    )

    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.92])
    fig.savefig(FIGURES_DIR / "fig2a_heatmap.svg", format="svg")
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig2a_heatmap.png", dpi=160)
    plt.close(fig)
    return corr_ordered, least_corr


def make_figure_2b(
    cs: pd.DataFrame | None = None,
    preview_dir: Path | None = None,
) -> None:
    set_plot_style()
    if cs is None:
        cs = load_cross_section()

    score_cols = ["s_gdppc", "s_net", "s_life", "s_u5mr", "s_ter", "s_lfpf"]
    y_labels = [SCORE_LABELS[c] for c in score_cols]
    world_medians = cs[score_cols].median()

    # Focus country first, then ordered by I1 score descending
    panel_order = ["DZA", "KOR", "SLV", "GTM", "PAK", "MRT"]

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.9), sharex=True, sharey=True)
    axes_flat = axes.flatten()
    y_pos = np.arange(len(score_cols))

    for idx, iso in enumerate(panel_order):
        ax = axes_flat[idx]
        row = cs.loc[iso]
        scores = row[score_cols].to_numpy(dtype=float)
        color = COUNTRY_COLORS[iso]
        is_focus = iso == FOCUS_COUNTRY

        for x_ref in [0.0, 0.25, 0.5, 0.75, 1.0]:
            ax.axvline(x_ref, color="#F1F5F9", linewidth=0.9, zorder=0)

        ax.barh(
            y_pos,
            scores,
            height=0.46,
            color=color,
            alpha=0.22 if not is_focus else 0.30,
            edgecolor="none",
            zorder=2,
        )
        ax.hlines(y_pos, 0, scores, color=color, linewidth=2.2, zorder=3)
        ax.scatter(
            scores,
            y_pos,
            color=color,
            s=44,
            zorder=4,
            label="Country score" if idx == 0 else None,
        )

        ax.scatter(
            world_medians.to_numpy(),
            y_pos,
            marker="D",
            s=25,
            facecolor="white",
            edgecolor="#475569",
            linewidth=1.1,
            zorder=5,
            label="137-country median" if idx == 0 else None,
        )

        # Clean right-aligned tabular column of score values (never collides with markers)
        for y_i, val in enumerate(scores):
            highlight = (iso == "DZA" and y_i == 5) or (iso == "MRT" and y_i == 4)
            ax.text(
                1.17,
                y_i,
                f"{val:.2f}",
                va="center",
                ha="right",
                fontsize=8.8,
                fontweight="bold" if highlight else "normal",
                color=color if highlight else "#334155",
            )

        title_suffix = " (Focus)" if is_focus else (" (Benchmark)" if iso == "PAK" else "")
        ax.set_title(
            f"{COUNTRY_LABELS[iso]}{title_suffix}  [I3 #{int(row['rank_I3'])}]",
            fontsize=10.6,
            fontweight="bold",
            color=color,
            loc="left",
            pad=7,
        )
        ax.set_xlim(-0.02, 1.21)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1.0"])

        if idx % 3 == 0:
            ax.set_yticks(y_pos)
            ax.set_yticklabels(y_labels, fontsize=9.5)
        else:
            ax.tick_params(axis="y", length=0)

        if is_focus:
            for side in ["left", "bottom"]:
                ax.spines[side].set_color(color)
                ax.spines[side].set_linewidth(1.3)

    # Invert shared y-axis once so GDP per capita appears at top and Women's LFP at bottom
    axes_flat[0].invert_yaxis()

    handles, leg_labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.962),
        frameon=False,
        ncol=2,
        fontsize=9.3,
    )

    fig.suptitle(
        "Small-Multiple Goalpost Profiles: Where Countries Break the Typical Development Bundle",
        fontsize=12.8,
        fontweight="bold",
        x=0.02,
        y=0.98,
        ha="left",
    )
    fig.text(
        0.02,
        0.930,
        "Normalized 0–1 goalpost scores across the six Question 1 dimensions (open diamonds mark 137-country medians).",
        fontsize=9.6,
        color="#475569",
    )
    fig.text(
        0.02,
        0.012,
        "Source: World Bank WDI (2019–2024 latest). Fixed goalposts from Question 1; under-5 mortality reversed so 1 = best.",
        fontsize=8.5,
        color="#64748B",
    )

    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.91])
    fig.savefig(FIGURES_DIR / "fig2b_profiles.svg", format="svg")
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig2b_profiles.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cs_df = load_cross_section()
    _, least = make_figure_2a(cs_df)
    make_figure_2b(cs_df)
    print("Saved figures/fig2a_heatmap.svg and figures/fig2b_profiles.svg")
    print("Least correlated indicator:", least)
