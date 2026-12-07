# Defensive Player Value from Play-by-Play (2021–2025)

Can public play-by-play data produce an individual defensive value number that is **stable year to year, tied to the player rather than his team, and useful for a contract screen**? This project builds a series of models, tests each one against a simple baseline, and reports where the signal is and where it isn't.

## TL;DR

- A play-level **shared EPA credit model** (splitting each play's EPA among defenders) was **not more stable than a plain count of tackles, sacks, hits, PDs and INTs** at any position, and was much worse for cornerbacks.
- The plain count's stability comes largely from **tackles, which reflect role and usage more than value**. Disruptive events repeat well only for the defensive line.
- **Edge pass rush is the one clearly measurable skill** (year-over-year r ≈ 0.56 per 100 pass-rush snaps). Interior linemen are weaker (≈ 0.35). Coverage value can't be measured from credited events.
- **EPA weighting and shrinkage did not beat plain sacks + hits per pass snap.** The lasting contribution is the testing framework, the uncertainty intervals and the contract join, not a better rate stat.
- A **contract screen** pairing pass-rush value with pay is a lead generator, not a pricing model: pay is only loosely tied to one season of value (R² 0.22 edge, 0.27 interior).

## Data

All public, via [nflverse](https://github.com/nflverse/nflverse-data): play-by-play (nflfastR), participation (who was on the field), snap counts, the players table, and Over The Cap contracts. Regular seasons 2021–2025. The scripts download everything automatically.

## Methods in brief

| Step | What it does | Script |
|---|---|---|
| Credit split | Each pass/run play's defensive EPA is split into pieces that add back to the total. Pass: pressure (value learned from league data), YAC (exact, from `yac_epa`), coverage (remainder). Run: a layer model by depth of the stop (DL / LB / DB). Credited players get their piece by role weight. | `shared_epa_credit_multiseason.py` |
| Team bucket | EPA with no credited player is allocated to the defenders on the field for that play (participation data). | `prototype_2025/` |
| Shrinkage | Credit per 100 snaps is shrunk toward the position-group mean (empirical Bayes), giving 80% intervals. | all scripts |
| Event weights | Each event valued at its league-average EPA (sack 1.4, QB hit 0.3, INT 2.8, fumble recovery 3.6, …) × counts. | `shared_epa_credit_events.py` |
| Pass-rush metric | Sack/QB-hit value per 100 pass-rush snaps for EDGE and IDL, a team-level validity test, and a contract screen. | `shared_epa_credit_passrush.py` |

**Tests:** split-half reliability, year-over-year stability (4 season pairs), movers vs stayers, and a team-level validity test. A plain, unweighted event count is the baseline every version has to beat.

## Findings

### 1. The EPA models did not beat a plain event count

![YoY stability by position](figures/fig1_yoy_stability_by_position.png)

| Position | EPA credit (shrunk) | Event-weighted (shrunk) | Plain event count |
|---|---|---|---|
| DL | 0.40 | 0.28 | 0.42 |
| LB | 0.43 | 0.25 | 0.41 |
| S | 0.31 | 0.29 | 0.45 |
| CB | 0.10 | 0.11 | 0.43 |

Cornerback credit barely repeats at all (0.10).

### 2. The EPA credit loses signal when players change teams

![Movers vs stayers](figures/fig2_movers_vs_stayers.png)

For example, DL falls from 0.44 (same team) to 0.24 (changed team) under the EPA credit, while the plain count holds near 0.4 for both. Mover samples are small (about 70–180 players per group).

### 3. The plain count looks stable mostly because of tackles

![Stability by event type](figures/fig3_stability_by_event_type.png)

Tackles are the most stable component for LB, S and CB (0.44–0.55) but mostly measure role. Disruptive events (TFL, sacks, hits, PD, INT) repeat well only for DL (0.60), driven by pass rush (0.61). Corner PD + INT barely repeats (0.12).

### 4. Pass rush is real and repeatable, especially on the edge

![Pass rush year over year](figures/fig4_pass_rush_yoy_scatter.png)

| Group | Weighted | Shrunk | Plain sacks + hits |
|---|---|---|---|
| Edge | 0.56 | 0.50 | 0.64 |
| Interior | 0.35 | 0.37 | 0.46 |
| Edge, changed team | 0.41 | 0.39 | 0.48 |

The weighted and shrunk versions did **not** beat plain sacks + hits per pass snap, partly because sacks carry the most weight and are the noisiest event.

### 5. Player-level data adds a little to team-level prediction

![Team validity](figures/fig5_team_validity.png)

Using last year's player values to predict next season's **team** pass rush (128 team-seasons, after roster turnover), the lineup value correlates about 0.21 with pass-rush results, versus 0.12 for the team's own prior result and 0.28 for a lineup built from plain sacks + hits. The gain over a team's own history is small (1–3 points of R²), and about 30% of lineup snaps had no prior-year value.

### 6. Contract screen (2025)

![Contract screen](figures/fig6_contract_screen_2025.png)

Pay is only loosely tied to one season of pass-rush value (APY as a share of the cap: R² 0.22 edge, 0.27 interior). The screen (`results/contract_screen_2025.csv`) flags players whose 80% interval excludes zero in the same direction as the pay gap. Treat it as a lead generator: stars are priced on multi-year production and scarcity, hybrid edge/LB labels create some false flags, and a single-season pay line is noisy.

## Limitations

- Credit exists only on plays where a defender was credited. Touchdowns and many big gains have no credited defender, so the model has no player evidence there.
- Sacks and QB hits are not true pressures; hurries, double-teams and run defense are not measured.
- League-level parameters are fit per season (not out-of-time). Position groups come from the current nflverse/Over The Cap tables.
- Stability is not validity: a metric can be repeatable because it measures role. It has not been checked against an outside benchmark (e.g. PFF grades).
- No aging curves or projections: five seasons is too few, and even pass rush is only moderately stable.

## Next steps

1. Add coverage/tracking data (targets, separation, allowed completions) to measure DBs.
2. Use true pressure data instead of sacks and hits.
3. Validate against an outside benchmark.
4. Extend to 8–10 seasons, then build contract projections for edge and interior DL only.

## Reproduce

```bash
pip install -r requirements.txt
cd scripts
python3 shared_epa_credit_multiseason.py     # credit model, year-over-year and mover tests
python3 shared_epa_credit_events.py          # event-weighted version
python3 shared_epa_credit_passrush.py        # pass-rush metric, team validity, contract screen
python3 make_figures.py                      # rebuilds ../figures and one results table
```

The first run downloads roughly 350 MB of nflverse data into `scripts/nflverse_data/` and takes 20–30 minutes; later runs reuse the cache. The scripts write their workbooks and CSVs next to themselves. `prototype_2025/` holds the first single-season versions (run the v3 script and it runs v2 first).

## Repository layout

```
figures/        six charts used above
results/        summary tables as CSV (stability, event weights, team validity, pay line, contract screen)
data/           player-season tables (credit model, event-weighted, pass rush)
scripts/        analysis scripts, plus prototype_2025/ for the single-season versions
```

## Data and attribution

Built on nflverse data (nflfastR play-by-play, participation, snap counts, players) and Over The Cap contract data distributed through nflverse. Please check each source's license and terms before redistributing; `results/contract_screen_2025.csv` contains contract figures, and the player-season data file for pass rush is provided without contract columns.
