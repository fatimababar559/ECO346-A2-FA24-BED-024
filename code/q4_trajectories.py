"""
Question 4: Your countries among the world's trajectories
(Ch. 6: many trajectories, event time, convergence)
Generates:
  - Figure 4a (`figures/fig4a_world_trajectories.svg`)
  - Figure 4b (`figures/fig4b_event_time.svg`)
  - Figure 4c (`figures/fig4c_sigma_convergence.svg`)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from common import (
    COUNTRY_COLORS,
    COUNTRY_LABELS,
    FIGURES_DIR,
    FOCUS_COUNTRY,
    SIX_COUNTRIES,
    load_panel,
    repel_positions,
    set_plot_style,
)


def make_figure_4a(
    panel: pd.DataFrame,
    preview_dir: Path | None = None,
) -> None:
    set_plot_style()
    fig, ax = plt.subplots(figsize=(10.4, 6.6))

    piv = panel.pivot(index="year", columns="countrycode", values="gdppc")
    years = piv.index.to_numpy()

    other_codes = [c for c in piv.columns if c not in SIX_COUNTRIES]
    for c in other_codes:
        ax.plot(years, piv[c].to_numpy(), color="#CBD5E1", linewidth=0.65, alpha=0.55, zorder=1)

    end_logs = {iso: float(np.log10(piv.loc[2022, iso])) for iso in SIX_COUNTRIES}
    label_logs = repel_positions(end_logs, min_gap=0.09)

    for iso in SIX_COUNTRIES:
        is_focus = iso == FOCUS_COUNTRY
        color = COUNTRY_COLORS[iso]
        lw = 2.8 if is_focus else 2.0
        z = 5 if is_focus else 4
        series = piv[iso].to_numpy()
        ax.plot(years, series, color=color, linewidth=lw, zorder=z)
        ax.scatter([2022], [series[-1]], color=color, s=30 if is_focus else 20, zorder=z + 1)

        label_y = 10.0 ** label_logs[iso]
        suffix = " (Focus)" if is_focus else ""
        ax.text(
            2022.8,
            label_y,
            f"{COUNTRY_LABELS[iso]}{suffix} (${series[-1]:,.0f})",
            va="center",
            ha="left",
            fontsize=9.5 if is_focus else 9.0,
            fontweight="bold" if is_focus else "normal",
            color=color,
        )

    ax.set_yscale("log")
    ticks = [500, 1000, 2500, 5000, 10000, 25000, 50000, 100000]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax.set_xlim(1950, 2042)
    ax.set_xticks([1950, 1960, 1970, 1980, 1990, 2000, 2010, 2022])
    ax.set_ylim(300, 165000)
    ax.grid(axis="y", color="#F1F5F9", linewidth=0.8)

    ax.set_xlabel("Year")
    ax.set_ylabel("GDP per capita (2011 international $, log scale)")

    fig.suptitle(
        "Six Trajectories Against the World Distribution (141 Countries, 1950–2022)",
        fontsize=12.8,
        fontweight="bold",
        x=0.03,
        y=0.982,
        ha="left",
    )
    fig.text(
        0.03,
        0.922,
        "South Korea rose from the bottom quartile to high income, while the other five followed slower trajectories.",
        fontsize=9.5,
        color="#475569",
    )
    fig.text(
        0.03,
        0.012,
        "Source: Maddison Project Database 2023 (balanced panel 1950–2022, excluding RUS, SUN, CSK, YUG; N = 141 countries).",
        fontsize=8.5,
        color="#64748B",
    )

    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.91])
    fig.savefig(FIGURES_DIR / "fig4a_world_trajectories.svg", format="svg")
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig4a_world_trajectories.png", dpi=160)
    plt.close(fig)


def make_figure_4b(
    panel: pd.DataFrame,
    preview_dir: Path | None = None,
) -> dict[str, int]:
    set_plot_style()
    fig, ax = plt.subplots(figsize=(10.2, 6.6))

    ax.axhline(100, color="#64748B", linestyle="--", linewidth=1.0, zorder=1)
    ax.axvline(0, color="#64748B", linestyle=":", linewidth=1.1, zorder=1)

    doubling_years: dict[str, int] = {}
    event_series: dict[str, pd.Series] = {}
    right_endpoints_25: dict[str, float] = {}
    max_val = 100.0

    for iso in SIX_COUNTRIES:
        df_c = panel[panel["countrycode"] == iso].sort_values("year").set_index("year")
        y_1950 = float(df_c.loc[1950, "gdppc"])
        doubled = df_c[df_c["gdppc"] >= 2.0 * y_1950]
        t0 = int(doubled.index[0])
        doubling_years[iso] = t0

        y_t0 = float(df_c.loc[t0, "gdppc"])
        df_c = df_c.copy()
        df_c["event_t"] = df_c.index - t0
        df_c["index_t0"] = 100.0 * df_c["gdppc"] / y_t0

        window = df_c[(df_c["event_t"] >= -10) & (df_c["event_t"] <= 25)]
        s = window.set_index("event_t")["index_t0"]
        event_series[iso] = s
        max_val = max(max_val, float(s.max()))
        if int(s.index[-1]) == 25:
            right_endpoints_25[iso] = float(s.iloc[-1])

    repelled_25 = repel_positions(right_endpoints_25, min_gap=26.0)

    for iso in SIX_COUNTRIES:
        s = event_series[iso]
        t0 = doubling_years[iso]
        is_focus = iso == FOCUS_COUNTRY
        color = COUNTRY_COLORS[iso]
        lw = 2.8 if is_focus else 2.0
        z = 5 if is_focus else 3

        ax.plot(s.index.to_numpy(), s.to_numpy(), color=color, linewidth=lw, zorder=z)
        end_t = int(s.index[-1])
        end_v = float(s.iloc[-1])
        ax.scatter([end_t], [end_v], color=color, s=30 if is_focus else 22, zorder=z + 1)

        label_txt = f"{COUNTRY_LABELS[iso]} ($t_0 = {t0}$)"
        if end_t == 25:
            ly = repelled_25[iso]
            if abs(ly - end_v) > 3.0:
                ax.plot([25.15, 25.55], [end_v, ly], color=color, lw=0.8, alpha=0.65)
            ax.text(
                25.65,
                ly,
                label_txt,
                va="center",
                ha="left",
                fontsize=9.5 if is_focus else 9.0,
                fontweight="bold" if is_focus else "normal",
                color=color,
            )
        else:
            # Guatemala stops at t = +11 (year 2022); place callout cleanly above middle cluster
            ax.annotate(
                f"{label_txt}\nends in 2022 ($t = +{end_t}$)",
                xy=(end_t, end_v),
                xytext=(14.0, 220),
                fontsize=9.0,
                color=color,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": color, "lw": 0.95},
            )

    ax.scatter([0], [100], color="#0F172A", s=40, zorder=6)
    ax.text(
        -9.6,
        max_val * 0.98,
        "$t = 0$: First year GDP per capita $\\geq 2 \\times y_{1950}$ (Index = 100)",
        fontsize=9.1,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#E2E8F0"},
    )

    ax.set_xlim(-10.5, 34.8)
    ax.set_ylim(30, max_val * 1.09)
    ax.set_xticks([-10, -5, 0, 5, 10, 15, 20, 25])
    ax.set_xticklabels(["-10", "-5", "0\n(Doubling)", "+5", "+10", "+15", "+20", "+25"])
    ax.grid(axis="y", color="#F1F5F9", linewidth=0.8)

    ax.set_xlabel("Event time $t$ (years relative to doubling year $t_0$)")
    ax.set_ylabel("GDP per capita index ($t = 0$ set to $100$)")

    fig.suptitle(
        "Event-Time Trajectories Around Each Country's Doubling Year ($t = -10$ to $+25$)",
        fontsize=12.8,
        fontweight="bold",
        x=0.03,
        y=0.982,
        ha="left",
    )
    fig.text(
        0.03,
        0.922,
        "Aligning at doubling ($t = 0$) contrasts South Korea's post-doubling takeoff with resource plateaus in Mauritania and Algeria.",
        fontsize=9.4,
        color="#475569",
    )
    fig.text(
        0.03,
        0.012,
        "Source: Maddison Project Database 2023. Doubling year is the first year after 1950 with GDP per capita at least twice its 1950 value.",
        fontsize=8.5,
        color="#64748B",
    )

    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.91])
    fig.savefig(FIGURES_DIR / "fig4b_event_time.svg", format="svg")
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig4b_event_time.png", dpi=160)
    plt.close(fig)
    return doubling_years


def make_figure_4c(
    panel: pd.DataFrame,
    preview_dir: Path | None = None,
) -> dict[str, float]:
    set_plot_style()
    fig, ax = plt.subplots(figsize=(9.8, 6.0))

    piv_log = panel.pivot(index="year", columns="countrycode", values="log_gdppc")
    years = piv_log.index.to_numpy()

    sd_six = piv_log[SIX_COUNTRIES].std(axis=1, ddof=1)
    sd_world = piv_log.std(axis=1, ddof=1)

    col_six = COUNTRY_COLORS[FOCUS_COUNTRY]
    col_world = "#334155"

    ax.plot(years, sd_world.to_numpy(), color=col_world, linewidth=2.3, linestyle="--", zorder=3)
    ax.plot(years, sd_six.to_numpy(), color=col_six, linewidth=2.6, zorder=4)

    for series, color, name in [
        (sd_world, col_world, "All 141 countries (World)"),
        (sd_six, col_six, "Assigned six countries"),
    ]:
        v50 = float(series.loc[1950])
        v22 = float(series.loc[2022])
        ax.scatter([1950, 2022], [v50, v22], color=color, s=38, zorder=5)
        ax.text(
            1950.5,
            v50 + 0.04,
            f"1950: {v50:.2f}",
            fontsize=9.2,
            fontweight="bold",
            color=color,
        )
        ax.text(
            2023.0,
            v22,
            f"{name}\n2022: {v22:.2f}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=color,
        )

    yr_min = int(sd_six.idxmin())
    val_min = float(sd_six.min())
    ax.scatter([yr_min], [val_min], color=col_six, s=26, zorder=5)
    ax.annotate(
        f"Initial catch-up trough\n({yr_min}: {val_min:.2f})",
        xy=(yr_min, val_min),
        xytext=(1973, 0.35),
        fontsize=8.7,
        color="#475569",
        arrowprops={"arrowstyle": "->", "color": "#94A3B8", "lw": 0.8},
    )

    ax.set_xlim(1949, 2040)
    ax.set_xticks([1950, 1960, 1970, 1980, 1990, 2000, 2010, 2022])
    ax.set_ylim(0.25, 1.42)
    ax.grid(axis="y", color="#F1F5F9", linewidth=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("Standard deviation of log GDP per capita")

    fig.suptitle(
        "Sigma Convergence Test: Dispersion of Log GDP per Capita (1950–2022)",
        fontsize=12.8,
        fontweight="bold",
        x=0.03,
        y=0.982,
        ha="left",
    )
    fig.text(
        0.03,
        0.922,
        "Both our six-country group (0.62 to 0.84) and the 141-country world (0.94 to 1.27) diverged overall since 1950.",
        fontsize=9.5,
        color="#475569",
    )
    fig.text(
        0.03,
        0.012,
        "Source: Maddison Project Database 2023. Sample standard deviation (N - 1 denominator) of natural log GDP per capita.",
        fontsize=8.5,
        color="#64748B",
    )

    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.91])
    fig.savefig(FIGURES_DIR / "fig4c_sigma_convergence.svg", format="svg")
    if preview_dir is not None:
        fig.savefig(preview_dir / "fig4c_sigma_convergence.png", dpi=160)
    plt.close(fig)

    return {
        "sd6_1950": round(float(sd_six.loc[1950]), 2),
        "sd6_2022": round(float(sd_six.loc[2022]), 2),
        "sd141_1950": round(float(sd_world.loc[1950]), 2),
        "sd141_2022": round(float(sd_world.loc[2022]), 2),
    }


if __name__ == "__main__":
    panel_df = load_panel()
    make_figure_4a(panel_df)
    doubling = make_figure_4b(panel_df)
    sigma_stats = make_figure_4c(panel_df)
    print("Saved figures/fig4a_world_trajectories.svg, fig4b_event_time.svg, fig4c_sigma_convergence.svg")
    print(f"Focus country ({COUNTRY_LABELS[FOCUS_COUNTRY]}) doubling year: {doubling[FOCUS_COUNTRY]}")
    print(
        f"Six-country SD of log GDP per capita: 1950 = {sigma_stats['sd6_1950']:.2f}, "
        f"2022 = {sigma_stats['sd6_2022']:.2f}"
    )
