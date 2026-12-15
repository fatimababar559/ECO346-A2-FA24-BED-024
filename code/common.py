"""
Common data loader, definitions, and plotting styles for ECO346 Assignment 2.
Registration No.: FA24-BED-024 (Section B)
Assigned countries: Algeria (DZA, focus), Mauritania (MRT), El Salvador (SLV),
                    Guatemala (GTM), Korea, Rep. (KOR), plus Pakistan (PAK).

Rule 2 compliance: All datasets are read directly over HTTPS from the course
GitHub repository with no local CSV copies stored on disk.
"""

from __future__ import annotations

import io
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# Remote course repository URLs (read directly; no local copies)
WDI_URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/wdi_multi.csv"
COUNTRIES_URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/countries.csv"
MPD_URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/mpd2023.csv"

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Student country assignment (FA24-BED-024)
FOCUS_COUNTRY = "DZA"
SIX_COUNTRIES = ["DZA", "MRT", "SLV", "GTM", "KOR", "PAK"]

COUNTRY_LABELS = {
    "DZA": "Algeria",
    "MRT": "Mauritania",
    "SLV": "El Salvador",
    "GTM": "Guatemala",
    "KOR": "Korea, Rep.",
    "PAK": "Pakistan",
}

# Colorblind-safe high-contrast palette (focus country Algeria in bold crimson)
COUNTRY_COLORS = {
    "DZA": "#C1121F",  # Focus: Crimson red
    "KOR": "#0077B6",  # Sapphire blue
    "SLV": "#7B2CBF",  # Royal violet
    "GTM": "#D97706",  # Golden amber
    "PAK": "#1B7837",  # Benchmark: Forest green
    "MRT": "#8C510A",  # Sienna brown
}

INDICATORS_8 = [
    "gdppc_ppp",
    "life_exp",
    "u5mr",
    "ter_gross",
    "internet",
    "lfp_female",
    "fertility",
    "urban",
]

INDICATOR_LABELS = {
    "gdppc_ppp": "Log GDP per capita (PPP)",
    "life_exp": "Life expectancy",
    "u5mr": "Under-5 mortality",
    "ter_gross": "Tertiary enrollment",
    "internet": "Internet use",
    "lfp_female": "Women's LFP",
    "fertility": "Fertility rate",
    "urban": "Urban population",
}

SCORE_LABELS = {
    "s_gdppc": "GDP per capita (log)",
    "s_life": "Life expectancy",
    "s_u5mr": "Child survival (U5MR rev.)",
    "s_ter": "Tertiary enrollment",
    "s_net": "Internet use",
    "s_lfpf": "Women's LFP",
}


def fetch_remote_csv(url: str, timeout: int = 30) -> pd.DataFrame:
    """Read a CSV directly from the remote GitHub URL into memory."""
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.text))


def load_cross_section(
    wdi: pd.DataFrame | None = None,
    countries: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build the 137-country cross-section for Questions 1-2:
    Latest non-missing value per country between 2019 and 2024 on the 8 indicators,
    keeping only countries with all 8 values, plus goalpost scores and indices I1-I3.
    """
    if wdi is None:
        wdi = fetch_remote_csv(WDI_URL)
    if countries is None:
        countries = fetch_remote_csv(COUNTRIES_URL)

    wdi_window = (
        wdi[(wdi["year"] >= 2019) & (wdi["year"] <= 2024)]
        .sort_values(["iso3", "year"])
        .copy()
    )

    # Latest non-missing value between 2019 and 2024 on each of the 8 indicators
    cs = wdi_window.groupby("iso3")[INDICATORS_8].last().dropna(subset=INDICATORS_8).copy()
    assert len(cs) == 137, f"Expected 137 countries in cross-section, got {len(cs)}"

    # Attach country metadata matched by three-letter iso3 code
    meta = countries.set_index("iso3")[["country", "region", "region_name", "income_group"]]
    cs = cs.join(meta, how="left")

    # Goalpost scores: score = (x - min) / (max - min), cut at 0 and 1
    cs["s_gdppc"] = np.clip(
        (np.log(cs["gdppc_ppp"]) - np.log(100.0)) / (np.log(75000.0) - np.log(100.0)),
        0.0,
        1.0,
    )
    cs["s_life"] = np.clip((cs["life_exp"] - 20.0) / (85.0 - 20.0), 0.0, 1.0)
    cs["s_u5mr"] = np.clip((cs["u5mr"] - 200.0) / (0.0 - 200.0), 0.0, 1.0)
    cs["s_ter"] = np.clip((cs["ter_gross"] - 0.0) / (100.0 - 0.0), 0.0, 1.0)
    cs["s_net"] = np.clip((cs["internet"] - 0.0) / (100.0 - 0.0), 0.0, 1.0)
    cs["s_lfpf"] = np.clip((cs["lfp_female"] - 0.0) / (100.0 - 0.0), 0.0, 1.0)

    score_5 = ["s_gdppc", "s_life", "s_u5mr", "s_ter", "s_net"]
    score_6 = score_5 + ["s_lfpf"]

    # Three composite indices
    cs["I1"] = cs[score_5].mean(axis=1)
    cs["I2"] = np.prod(cs[score_5].to_numpy(), axis=1) ** (1.0 / 5.0)
    cs["I3"] = cs[score_6].mean(axis=1)

    # World ranks (rank 1 = highest)
    for col in ["I1", "I2", "I3"]:
        cs[f"rank_{col}"] = cs[col].rank(ascending=False, method="min").astype(int)

    return cs


def load_panel(
    mpd: pd.DataFrame | None = None,
    countries: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build the 141-country balanced panel for Questions 3-4:
    From mpd2023.csv, keep 1950-2022 and countries with a gdppc value in all 73 years,
    dropping RUS, SUN, CSK, and YUG.
    """
    if mpd is None:
        mpd = fetch_remote_csv(MPD_URL)
    if countries is None:
        countries = fetch_remote_csv(COUNTRIES_URL)

    excluded = {"RUS", "SUN", "CSK", "YUG"}
    sub = mpd[
        (mpd["year"] >= 1950)
        & (mpd["year"] <= 2022)
        & (~mpd["countrycode"].isin(excluded))
    ].copy()

    year_counts = sub.dropna(subset=["gdppc"]).groupby("countrycode")["year"].nunique()
    balanced_codes = year_counts[year_counts == 73].index

    panel = (
        sub[sub["countrycode"].isin(balanced_codes)]
        .sort_values(["countrycode", "year"])
        .reset_index(drop=True)
    )
    n_countries = panel["countrycode"].nunique()
    assert n_countries == 141, f"Expected 141 countries in panel, got {n_countries}"

    # Match WDI standardized country names where available via iso3 == countrycode
    wdi_names = countries.set_index("iso3")["country"].to_dict()
    panel["country_wdi"] = panel["countrycode"].map(wdi_names).fillna(panel["country"])
    panel["log_gdppc"] = np.log(panel["gdppc"])
    return panel


def set_plot_style() -> None:
    """Configure clean publication-quality matplotlib defaults for SVG output."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.edgecolor": "#4A5568",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",  # Keep text crisp and editable/searchable in SVG
        }
    )


def repel_positions(targets: dict[str, float], min_gap: float) -> dict[str, float]:
    """
    Adjust 1D label positions so adjacent labels maintain at least `min_gap`
    separation while staying as close as possible to their true data positions.
    """
    if not targets:
        return {}
    items = sorted(targets.items(), key=lambda kv: kv[1])
    keys = [k for k, _ in items]
    pos = np.array([v for _, v in items], dtype=float)

    # Forward pass: push down overlapping items
    for i in range(1, len(pos)):
        if pos[i] - pos[i - 1] < min_gap:
            pos[i] = pos[i - 1] + min_gap

    # Backward re-centering pass: pull groups back toward original center
    orig = np.array([v for _, v in items], dtype=float)
    shift = np.mean(pos - orig)
    pos -= shift
    for i in range(1, len(pos)):
        if pos[i] - pos[i - 1] < min_gap:
            pos[i] = pos[i - 1] + min_gap
    for i in range(len(pos) - 2, -1, -1):
        if pos[i + 1] - pos[i] < min_gap:
            pos[i] = pos[i + 1] - min_gap

    return dict(zip(keys, pos))
