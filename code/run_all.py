"""
Master pipeline for ECO346 Assignment 2 (FA24-BED-024, Section B).
Reads all three datasets directly from the course GitHub repository (no local copies),
generates all seven SVG figures into `figures/`, and prints every required Google Form metric.
"""

from __future__ import annotations

from common import (
    COUNTRIES_URL,
    COUNTRY_LABELS,
    FOCUS_COUNTRY,
    INDICATOR_LABELS,
    MPD_URL,
    SIX_COUNTRIES,
    WDI_URL,
    fetch_remote_csv,
    load_cross_section,
    load_panel,
)
from q1_rankings import make_figure_1
from q2_relationships import make_figure_2a, make_figure_2b
from q3_single_series import make_figure_3
from q4_trajectories import make_figure_4a, make_figure_4b, make_figure_4c


def main() -> None:
    print("Fetching remote datasets directly from course repository...")
    wdi = fetch_remote_csv(WDI_URL)
    countries = fetch_remote_csv(COUNTRIES_URL)
    mpd = fetch_remote_csv(MPD_URL)

    cs = load_cross_section(wdi=wdi, countries=countries)
    panel = load_panel(mpd=mpd, countries=countries)
    print(f"Verified sample counts: Cross-section = {len(cs)} countries; Panel = {panel['countrycode'].nunique()} countries.\n")

    # Question 1
    sub_q1 = make_figure_1(cs)
    focus_q1 = sub_q1.loc[FOCUS_COUNTRY]

    # Question 2
    _, least_corr = make_figure_2a(cs)
    make_figure_2b(cs)

    # Question 3
    q3_stats = make_figure_3(panel)

    # Question 4
    make_figure_4a(panel)
    doubling_years = make_figure_4b(panel)
    sigma_stats = make_figure_4c(panel)

    print("=" * 68)
    print("SUMMARY OF REPORTED NUMBERS (FA24-BED-024 · Section B)")
    print(f"Focus Country: {COUNTRY_LABELS[FOCUS_COUNTRY]} ({FOCUS_COUNTRY})")
    print("Assigned Set : " + ", ".join(f"{COUNTRY_LABELS[c]} ({c})" for c in SIX_COUNTRIES))
    print("=" * 68)
    print(
        f"Q1 | Focus country world ranks (out of 137): "
        f"I1 = {int(focus_q1['rank_I1'])}, I2 = {int(focus_q1['rank_I2'])}, I3 = {int(focus_q1['rank_I3'])}"
    )
    print(
        f"Q2 | Least correlated indicator: {least_corr} ({INDICATOR_LABELS[least_corr]})"
    )
    print(
        f"Q3 | Base year = {q3_stats['base_year']}; "
        f"Average annual growth rate (1950–2022) = {q3_stats['avg_annual_growth_pct']:.2f}%"
    )
    print(
        f"Q4 | Focus country doubling year = {doubling_years[FOCUS_COUNTRY]}; "
        f"SD of log GDP per capita (6 countries): 1950 = {sigma_stats['sd6_1950']:.2f}, "
        f"2022 = {sigma_stats['sd6_2022']:.2f}"
    )
    print("=" * 68)
    print("All 7 SVG figures saved to figures/.")


if __name__ == "__main__":
    main()
