# IPL Cricket Analytics (2008 to 2024)

**Tools:** Python, pandas, matplotlib, SciPy-style z-tests (done with numpy), Tableau Public (dashboard)

## 1. Questions
1. Does winning the toss help win the match?
2. Is it better to chase or to defend a total?
3. Which teams, batters and bowlers stand out?
4. How has scoring changed across seasons and match phases?

## 2. Data
- Kaggle "IPL Complete Dataset": **1,095 matches** and **260,920 ball-by-ball rows**, seasons 2008 to 2024.
- Renamed franchises were merged (e.g. Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings).
- 5 matches with no result were removed from win analysis.
- Batter balls exclude wides; bowler stats exclude byes/leg-byes and non-bowler dismissals (run outs etc.). Players with fewer than 500 balls are left out of rankings.

## 3. Charts
![Toss](results/charts/toss_by_decision.png)
![Team win %](results/charts/team_win_pct.png)
![Season trends](results/charts/season_trends.png)
![Top players](results/charts/top_players.png)
![Phase run rate](results/charts/phase_run_rate.png)

## 4. Key findings
- **The toss alone gives no clear edge.** Toss winners won 50.8% of 1,090 matches (z = 0.55, not statistically significant).
- **Chasing has a small, real advantage.** Chasing teams won 53.7% of 1,076 decided matches (z = 2.44, significant at the 5% level), though the gap is only about 3.7 percentage points.
- **Teams now choose to field first more often.** Toss winners who chose to field won 53.9% (700 matches) vs 45.4% when choosing to bat (390 matches). This is a pattern, not proof that fielding causes wins.
- **Most successful team (50+ matches): Chennai Super Kings, 58.2% wins**, then Mumbai Indians (55.2%) and Kolkata Knight Riders (52.2%).
- **Scoring is rising.** Average first-innings score went from about 161 in 2008 to about 190 in 2024.
- **Death overs (16-20) are the most productive phase** at 9.96 runs per over, against 7.86 in the powerplay and 7.79 in the middle overs.
- **Top run scorer: V Kohli (8,014 runs, strike rate 132.0).** Top wicket-taker: **YS Chahal (205 wickets)**.

## 5. Limitations
- Win percentage reflects results only, not team strength, and some teams (e.g. Deccan Chargers, 75 matches) have far fewer matches.
- Rule changes, venues and player availability are not controlled for.
- Differences like the chase advantage are small; with one dataset I treat them as patterns, not causes.


Built from the CSV files in `results/tableau_data/`.

## 7. How to run
```
pip install pandas numpy matplotlib
python project5_ipl_analysis.py --matches matches.csv --deliveries deliveries.csv --out results
```
