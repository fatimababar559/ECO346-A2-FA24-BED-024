"""
Question 3: One country, four views (Ch. 6: the single series, trend and cycle)
Focus country: Algeria (DZA), 1950-2022.
Generates Figure 3 (`figures/fig3_focus_four_views.svg`) and reports base year & growth rate.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter

from common import (
    COUNTRY_COLORS,
    COUNTRY_LABELS,
    FIGURES_DIR,
    FOCUS_COUNTRY,
    load_panel,
    set_plot_style,
)

BASE_YEAR = 1962  # Year of Algerian independence


def make_figure_3(
    panel: pd.DataFrame | None = None,
    preview_dir: Path | None = None,
) -> dict[str, float | int]:
    set_plot_style()
    if panel is None:
        panel = load_panel()

    dza = (
        panel[panel["countrycode"] == FOCUS_COUNTRY]
        .sort_values("year")
        .set_index("year")
        .copy()
    )

    years = dza.index.to_numpy()
    gdppc = dza["gdppc"].to_numpy()
    log_y = dza["log_gdppc"]

    base_val = float(dza.loc[BASE_YEAR, "gdppc"])
    dza["index_base"] = 100.0 * dza["gdppc"] / base_val

    # Centered 5-year moving average (strictly undefined at 1950-1951 and 2021-2022)
    dza["ma5_log"] = log_y.rolling(window=5, center=True).mean()

    # Hodrick-Prescott trend with lambda = 100
    _, hp_trend = hpfilter(log_y, lamb=100)
    dza["hp_log"] = hp_trend

    avg_growth = 100.0 * (float(log_y.loc[2022]) - float(log_y.loc[1950])) / 72.0

    focus_color = COUNTRY_COLORS[FOCUS_COUNTRY]
    dollar_fmt = FuncFormatter(lambda x, _: f"${x:,.0f}")
    year_ticks = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2022]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    ax_a, ax_b, ax_c, ax_d = axes.flatten()

    # --- Panel (a): Level on a linear axis ---
    ax_a.plot(years, gdppc, color=focus_color, linewidth=2.2)
    ax_a.fill_between(years, 0, gdppc, color=focus_color, alpha=0.07)
    ax_a.yaxis.set_major_formatter(dollar_fmt)
    ax_a.set_ylim(0, 15600)
    ax_a.set_xlim(1950, 2024)
    ax_a.set_xticks(year_ticks)
    ax_a.grid(axis="y", color="#EEF2F6", linewidth=0.8)
    ax_a.set_title("(a) Level on a Linear Axis", loc="left", fontsize=11.2)
    ax_a.set_ylabel("GDP per capita (2011 int'l $)")
    ax_a.annotate(
        "1962 independence\ntrough ($2,284)",
        xy=(1962, dza.loc[1962, "gdppc"]),
        xytext=(1965, 1100),
        fontsize=8.5,
        color="#475569",
        arrowprops={"arrowstyle": "->", "color": "#94A3B8", "lw": 0.8},
    )
    ax_a.annotate(
        "2000s hydrocarbon\nboom",
        xy=(2014, dza.loc[2014, "gdppc"]),
        xytext=(1991, 13200),
        fontsize=8.5,
        color="#475569",
        arrowprops={"arrowstyle": "->", "color": "#94A3B8", "lw": 0.8},
    )

    # --- Panel (b): Level on a log axis ---
    ax_b.plot(years, gdppc, color=focus_color, linewidth=2.2)
    ax_b.set_yscale("log")
    log_ticks = [2000, 3000, 5000, 8000, 14000]
    ax_b.set_yticks(log_ticks)
    ax_b.yaxis.set_major_formatter(dollar_fmt)
    ax_b.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax_b.set_ylim(1850, 16800)
    ax_b.set_xlim(1950, 2024)
    ax_b.set_xticks(year_ticks)
    ax_b.grid(axis="y", color="#EEF2F6", linewidth=0.8)
    ax_b.set_title("(b) Level on a Logarithmic Axis", loc="left", fontsize=11.2)
    ax_b.set_ylabel("GDP per capita (2011 int'l $, log scale)")
    ax_b.text(
        1952,
        12600,
        f"Avg. growth (1950–2022): {avg_growth:.2f}% / yr",
        fontsize=9.0,
        color=focus_color,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FECACA"},
    )

    # --- Panel (c): Index equal to 100 in base year (1962 = 100) ---
    ax_c.axhline(100, color="#64748B", linestyle="--", linewidth=1.0, zorder=1)
    ax_c.axvline(BASE_YEAR, color="#CBD5E1", linestyle=":", linewidth=1.0, zorder=1)
    ax_c.plot(years, dza["index_base"], color=focus_color, linewidth=2.2, zorder=3)
    ax_c.scatter([BASE_YEAR], [100.0], color=focus_color, s=46, zorder=4)
    idx_2022 = float(dza.loc[2022, "index_base"])
    ax_c.scatter([2022], [idx_2022], color=focus_color, s=30, zorder=4)
    ax_c.set_ylim(0, 670)
    ax_c.set_xlim(1950, 2024)
    ax_c.set_xticks(year_ticks)
    ax_c.grid(axis="y", color="#EEF2F6", linewidth=0.8)
    ax_c.set_title(f"(c) Index Equal to 100 in Base Year ({BASE_YEAR} = 100)", loc="left", fontsize=11.2)
    ax_c.set_ylabel(f"Index ({BASE_YEAR} = 100)")
    ax_c.set_xlabel("Year")
    ax_c.annotate(
        f"Base year {BASE_YEAR} = 100\n(Independence)",
        xy=(BASE_YEAR, 100),
        xytext=(1968, 52),
        fontsize=8.6,
        color="#334155",
        arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 0.8},
    )
    ax_c.annotate(
        f"2022: {idx_2022:.0f}",
        xy=(2022, idx_2022),
        xytext=(2009, 465),
        fontsize=8.8,
        fontweight="bold",
        color=focus_color,
        arrowprops={"arrowstyle": "->", "color": focus_color, "lw": 0.85},
    )

    # --- Panel (d): Log GDP per capita with centered 5-yr MA and HP trend (lambda=100) ---
    ax_d.axvspan(2018, 2022, color="#F1F5F9", zorder=0)
    ax_d.text(2020, 9.67, "2018–22", ha="center", fontsize=8.0, color="#64748B")
    ax_d.plot(
        years,
        log_y,
        color="#94A3B8",
        linewidth=1.35,
        label="Observed log GDP per capita",
        zorder=2,
    )
    ax_d.plot(
        years,
        dza["ma5_log"],
        color="#D97706",
        linewidth=2.2,
        linestyle="--",
        label="Centered 5-year MA (ends 2020)",
        zorder=3,
    )
    ax_d.plot(
        years,
        dza["hp_log"],
        color=focus_color,
        linewidth=2.2,
        label="HP trend ($\\lambda = 100$)",
        zorder=4,
    )
    ax_d.set_xlim(1950, 2024)
    ax_d.set_xticks(year_ticks)
    ax_d.set_ylim(7.55, 9.75)
    ax_d.grid(axis="y", color="#EEF2F6", linewidth=0.8)
    ax_d.set_title("(d) Log GDP per Capita: Trend vs. Moving Average", loc="left", fontsize=11.2)
    ax_d.set_ylabel("Natural log of GDP per capita")
    ax_d.set_xlabel("Year")
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)

    fig.suptitle(
        f"Algeria ({FOCUS_COUNTRY}), 1950–2022: Four Perspectives on Long-Run Growth and Trend Extraction",
        fontsize=13.0,
        fontweight="bold",
        x=0.02,
        y=0.98,
        ha="left",
    )
    fig.text(
        0.02,
        0.012,
        "Source: Maddison Project Database 2023 (2011 international dollars). Shaded band in (d) marks the last five years (2018–2022).",
        fontsize=8.5,
        color="#64748B",
    )

    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.94])
    fig.savefig(FIGURES_DIR / "fig3_focus_four_views.svg", format="svg")
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig3_focus_four_views.png", dpi=160)
    plt.close(fig)

    return {
        "base_year": BASE_YEAR,
        "avg_annual_growth_pct": round(avg_growth, 2),
        "gdppc_1950": float(dza.loc[1950, "gdppc"]),
        "gdppc_2022": float(dza.loc[2022, "gdppc"]),
    }


if __name__ == "__main__":
    stats = make_figure_3()
    print("Saved figures/fig3_focus_four_views.svg")
    print(
        f"Focus country ({COUNTRY_LABELS[FOCUS_COUNTRY]}): "
        f"Base year = {stats['base_year']}, "
        f"Average annual growth rate (1950-2022) = {stats['avg_annual_growth_pct']:.2f}%"
    )
