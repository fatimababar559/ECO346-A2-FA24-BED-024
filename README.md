# ECO346: Data Visualization Techniques for Economists — Assignment 2

- **Registration Number:** `FA24-BED-024`
- **Section:** `B` (Fall 2026)
- **Language:** Python
- **Focus Country:** **Algeria (`DZA`)**
- **Assigned Countries:** Algeria (`DZA`, focus), Mauritania (`MRT`), El Salvador (`SLV`), Guatemala (`GTM`), Korea, Rep. (`KOR`), and Pakistan (`PAK`, common benchmark)

---

## Question 1: Ranking the World Three Ways

![Figure 1: World Ranks Under I1, I2, and I3](figures/fig1_rankings.svg)

### Reported Numbers
- **World ranks of focus country (Algeria, `DZA`, out of 137 countries):**
  - **I1 (Arithmetic mean, 5 indicators):** `82`
  - **I2 (Geometric mean, 5 indicators):** `79`
  - **I3 (Arithmetic mean, 6 indicators):** `94`

### Written Answer
Changing the indicators (I1 to I3) shifted our countries’ ranks far more than changing the formula (I1 to I2): absolute movements totaled 39 places across the six countries under I3 versus 17 under I2. Because the five core indicators correlate strongly (Spearman |r| = 0.72 to 0.88), most countries hold fairly balanced scores across them; geometric aggregation therefore produces modest changes, mainly penalizing Mauritania (117 to 125) for its very low tertiary enrollment score (0.06). Conversely, women’s labor force participation is nearly uncorrelated with the core bundle (|r| <= 0.13), injecting new variation that drops Algeria (82 to 94), Pakistan (116 to 128), and Mauritania (117 to 129) twelve places each. Readers of a single league table should not treat rank gaps as objective development rankings, since positions depend heavily on indicator choice.

---

## Question 2: How the Indicators Move Together, and Where Countries Break the Pattern

### Figure 2a: Spearman Rank Correlation Heatmap
![Figure 2a: Spearman Rank Correlations](figures/fig2a_heatmap.svg)

### Figure 2b: Six-Country Goalpost Profiles
![Figure 2b: Small-Multiple Country Profiles](figures/fig2b_profiles.svg)

### Reported Numbers
- **Least correlated indicator:** `lfp_female` (Women’s labor force participation; Spearman correlations with the other seven indicators range from `-0.07` to `+0.13`, mean `|r| = 0.04`).

### Written Answer
Women’s labor force participation is least correlated with the other seven indicators (Spearman r from -0.07 to +0.13; mean |r| = 0.04). Including an almost orthogonal indicator adds non-redundant information rather than echoing the socioeconomic gradient, causing major rank reversals when added to an index. Mauritania clearly departs from the heatmap’s positive core block, pairing strong child-survival (0.82) and life-expectancy (0.75) scores with near-zero tertiary enrollment (0.06), while Algeria scores 0.76 to 0.89 across income, health, and internet yet plunges to 0.14 on women’s participation. I chose small multiples because giving each country a dedicated panel makes within-country bottlenecks and benchmark gaps effortless to read without tangled polylines, though comparing all six countries on one specific indicator is harder than reading along a single parallel-coordinates axis.

---

## Question 3: One Country, Four Views (Algeria, 1950–2022)

![Figure 3: Four Views of Algeria's GDP per Capita](figures/fig3_focus_four_views.svg)

### Reported Numbers
- **Base year:** `1962`
- **Average annual growth rate of GDP per capita (1950–2022):** `2.54` (i.e., `2.54%` per year, computed as $100 \times (\ln y_{2022} - \ln y_{1950}) / 72$)

### Written Answer
Panel (b) gives the truer picture of Algeria’s growth because equal vertical distances on a logarithmic axis represent equal percentage changes. On panel (a)’s linear scale, late-period dollar gains visually dwarf rapid early post-independence expansion during the 1960s–1970s and exaggerate the 2000s hydrocarbon boom, whereas panel (b) reveals that proportional growth actually decelerated substantially after 1985. I selected 1962—Algeria’s year of independence—as the base year (1962 = 100) to benchmark post-colonial recovery from its wartime trough, reaching 591 by 2022. Choosing a peak base year such as 1985 = 100 would rescale the curve downward (2022 = 247) and emphasize over a decade spent below 100 during the 1986–1999 stagnation without altering growth rates. Across 2018–2022, the centered five-year moving average falls faster into the 2020 pandemic trough and terminates in 2020 because two future observations are unavailable, whereas the HP trend (lambda = 100) extends through 2022 via asymmetric endpoint weights while smoothing the shock.

---

## Question 4: Your Countries Among the World’s Trajectories

### Figure 4a: World Trajectories (1950–2022)
![Figure 4a: World Trajectories](figures/fig4a_world_trajectories.svg)

### Figure 4b: Event-Time Trajectories Around the Doubling Year
![Figure 4b: Event Time Trajectories](figures/fig4b_event_time.svg)

### Figure 4c: Sigma Convergence (1950–2022)
![Figure 4c: Sigma Convergence](figures/fig4c_sigma_convergence.svg)

### Reported Numbers
- **Doubling year of focus country (Algeria, `DZA`):** `1977`
- **Standard deviation of log GDP per capita across the six countries:**
  - **1950:** `0.62`
  - **2022:** `0.84`

### Written Answer
Between 1950 and 2022, our six countries diverged overall: the standard deviation of log GDP per capita rose from 0.62 to 0.84. Dispersion initially fell to 0.47 by 1970 as low-income South Korea and Mauritania grew toward middle-income Algeria, El Salvador, and Guatemala, before South Korea’s sustained industrialization drove sharp divergence. All 141 countries likewise diverged over 1950–2022 (0.94 to 1.27), though global dispersion remained wider throughout and flattened slightly after 2007. By aligning trajectories at each country’s doubling year (t = 0), Figure 4b uncovers post-takeoff dynamics hidden by calendar time in Figure 4a: Mauritania (1965) and South Korea (1966) doubled almost simultaneously, yet South Korea expanded over sevenfold within 25 years while Mauritania and Algeria (1977) plateaued after brief resource booms, and Guatemala only doubled in 2011. Because six countries constitute a tiny, non-random sample dominated by one extreme outlier (South Korea), group dispersion offers weak evidence about broader global convergence.

---

## Reproducibility

All scripts read `wdi_multi.csv`, `countries.csv`, and `mpd2023.csv` directly over HTTPS from the course GitHub repository (no local data copies):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python code/run_all.py
```
