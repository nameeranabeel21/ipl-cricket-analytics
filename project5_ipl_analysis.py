"""
PROJECT 5: IPL Cricket Analytics (Python, with exports for a Tableau dashboard)
===============================================================================
Data  : Kaggle "IPL Complete Dataset" (any version with matches.csv + deliveries.csv)
Run   : python project5_ipl_analysis.py --matches matches.csv --deliveries deliveries.csv --out results

Questions
---------
1. Does winning the toss actually help? And do teams now choose to field first more often?
2. Is chasing easier than defending, overall and for each team?
3. Which teams win the most (franchise renames cleaned up)?
4. Who are the most valuable batters and bowlers (with minimum-sample filters)?
5. How does scoring change by phase (powerplay / middle / death) and by season?

Outputs
-------
results/charts/*.png         charts for your README
results/tableau_data/*.csv   clean, summarised tables to load into Tableau Public
"""
import argparse
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--matches", default="matches.csv")
parser.add_argument("--deliveries", default="deliveries.csv")
parser.add_argument("--out", default="results")
args = parser.parse_args()

CH = os.path.join(args.out, "charts")
TB = os.path.join(args.out, "tableau_data")
os.makedirs(CH, exist_ok=True)
os.makedirs(TB, exist_ok=True)

matches = pd.read_csv(args.matches)
deliveries = pd.read_csv(args.deliveries)

# ============================================================ 1. CLEANING
# Different Kaggle versions use different column names
if "id" in matches.columns and "match_id" not in matches.columns:
    matches = matches.rename(columns={"id": "match_id"})
if "id" in deliveries.columns and "match_id" not in deliveries.columns:
    deliveries = deliveries.rename(columns={"id": "match_id"})
if "batsman" in deliveries.columns and "batter" not in deliveries.columns:
    deliveries = deliveries.rename(columns={"batsman": "batter"})

# Franchises renamed over the years: merge them or every team's record is split in two
TEAM_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Pune Warriors": "Pune Warriors India",
}
for df_, cols in [(matches, ["team1", "team2", "toss_winner", "winner"]),
                  (deliveries, ["batting_team", "bowling_team"])]:
    for c in cols:
        if c in df_.columns:
            df_[c] = df_[c].replace(TEAM_MAP)

# Calendar year is cleaner than the 'season' text ("2007/08", "2020/21")
matches["year"] = pd.to_datetime(matches["date"], errors="coerce").dt.year
if matches["year"].isna().all():
    matches["year"] = pd.to_numeric(matches["season"].astype(str).str[:4], errors="coerce")

print("=== DATA ===")
print(f"Matches: {len(matches)} | Ball-by-ball rows: {len(deliveries):,} | "
      f"Years: {int(matches['year'].min())} to {int(matches['year'].max())}")
no_result = matches["winner"].isna().sum()
print(f"Matches with no result (removed from win analysis): {no_result}")
m = matches.dropna(subset=["winner"]).copy()

# Chase / defend: who won batting second (chasing) vs batting first (defending)?
if "win_by_wickets" in m.columns:                       # older dataset layout
    chase_win = m["win_by_wickets"] > 0
    defend_win = m["win_by_runs"] > 0
else:                                                   # newer layout: result = runs / wickets / tie
    chase_win = m["result"].eq("wickets")
    defend_win = m["result"].eq("runs")
m["decided_by_runs_or_wkts"] = chase_win | defend_win
m["won_chasing"] = chase_win
m["toss_winner_won"] = m["toss_winner"] == m["winner"]

# ============================================================ 2. TOSS
n = len(m)
p_toss = m["toss_winner_won"].mean()
z_toss = (p_toss - 0.5) / np.sqrt(0.25 / n)
toss_by_decision = (m.groupby("toss_decision")["toss_winner_won"]
                    .agg(["mean", "count"]).rename(columns={"mean": "win_rate"}))
print("\n=== Q1: TOSS ===")
print(f"Toss winner won the match: {p_toss:.1%} of {n} matches (z vs 50% = {z_toss:.2f}; "
      f"|z| > 1.96 means statistically significant)")
print((toss_by_decision.assign(win_rate=lambda d: (d["win_rate"] * 100).round(1))).to_string())

# ============================================================ 3. CHASE vs DEFEND
d = m[m["decided_by_runs_or_wkts"]]
chase_pct = d["won_chasing"].mean()
z_chase = (chase_pct - 0.5) / np.sqrt(0.25 / len(d))
print("\n=== Q2: CHASING ===")
print(f"Chasing team won {chase_pct:.1%} of {len(d)} decided matches (z vs 50% = {z_chase:.2f})")

# ============================================================ 4. TEAMS
long = pd.concat([m[["team1", "year"]].rename(columns={"team1": "team"}),
                  m[["team2", "year"]].rename(columns={"team2": "team"})])
played = long["team"].value_counts().rename("matches")
wins = m["winner"].value_counts().rename("wins")
chase_wins = m[m["won_chasing"]]["winner"].value_counts().rename("wins_chasing")
defend_wins = m[m["decided_by_runs_or_wkts"] & ~m["won_chasing"]]["winner"].value_counts().rename("wins_defending")
teams = pd.concat([played, wins, chase_wins, defend_wins], axis=1).fillna(0).astype(int)
teams["win_pct"] = (teams["wins"] / teams["matches"] * 100).round(1)
teams = teams.sort_index().reset_index().rename(columns={"index": "team"})
teams.to_csv(os.path.join(TB, "team_summary.csv"), index=False)
big = teams[teams["matches"] >= 50].sort_values("win_pct", ascending=False)
print("\n=== Q3: TEAMS (50+ matches) ===")
print(big[["team", "matches", "wins", "win_pct"]].to_string(index=False))

# ============================================================ 5. SEASONS
season = m.groupby("year").agg(
    matches=("match_id", "count"),
    field_first_pct=("toss_decision", lambda s: (s == "field").mean() * 100),
).round(1)
if "inning" in deliveries.columns:
    first = deliveries[deliveries["inning"] == 1].groupby("match_id")["total_runs"].sum().rename("first_innings_runs")
    tmp = m[["match_id", "year"]].merge(first, on="match_id", how="left")
    season["avg_first_innings_score"] = tmp.groupby("year")["first_innings_runs"].mean().round(1)
season = season.reset_index()
season.to_csv(os.path.join(TB, "season_summary.csv"), index=False)
print("\n=== SEASON TRENDS ===")
print(season.to_string(index=False))

# ============================================================ 6. PLAYERS
legal_for_batter = ~deliveries.get("extras_type", pd.Series("", index=deliveries.index)).eq("wides")
bat = deliveries.assign(legal=legal_for_batter).groupby("batter").agg(
    runs=("batsman_runs", "sum"), balls=("legal", "sum"),
    fours=("batsman_runs", lambda s: (s == 4).sum()), sixes=("batsman_runs", lambda s: (s == 6).sum()))
bat["strike_rate"] = (bat["runs"] / bat["balls"] * 100).round(1)
bat = bat[bat["balls"] >= 500].sort_values("runs", ascending=False)
bat.reset_index().to_csv(os.path.join(TB, "batter_summary.csv"), index=False)
print("\n=== Q4: TOP 10 RUN SCORERS (500+ balls) ===")
print(bat.head(10).to_string())

et = deliveries.get("extras_type", pd.Series("", index=deliveries.index))
bowler_runs = deliveries["total_runs"].where(~et.isin(["byes", "legbyes", "penalty"]), 0)
legal_ball = ~et.isin(["wides", "noballs"])
kind = deliveries.get("dismissal_kind", pd.Series("", index=deliveries.index))
bowler_wicket = (deliveries.get("is_wicket", 0) == 1) & ~kind.isin(
    ["run out", "retired hurt", "retired out", "obstructing the field"])
bowl = deliveries.assign(br=bowler_runs, lb=legal_ball, bw=bowler_wicket).groupby("bowler").agg(
    runs_conceded=("br", "sum"), balls=("lb", "sum"), wickets=("bw", "sum"))
bowl["economy"] = (bowl["runs_conceded"] / (bowl["balls"] / 6)).round(2)
bowl = bowl[bowl["balls"] >= 500].sort_values("wickets", ascending=False)
bowl.reset_index().to_csv(os.path.join(TB, "bowler_summary.csv"), index=False)
print("\n=== TOP 10 WICKET-TAKERS (500+ legal balls) ===")
print(bowl.head(10).to_string())

# ============================================================ 7. PHASES
over = deliveries["over"] + (1 if deliveries["over"].min() == 0 else 0)
deliveries["phase"] = np.where(over <= 6, "Powerplay (1-6)", np.where(over <= 15, "Middle (7-15)", "Death (16-20)"))
phase = deliveries[deliveries["over"].notna()].assign(lb=legal_ball).groupby("phase").agg(
    runs=("total_runs", "sum"), balls=("lb", "sum"))
phase["run_rate"] = (phase["runs"] / (phase["balls"] / 6)).round(2)
phase = phase.reindex(["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"])
phase.reset_index().to_csv(os.path.join(TB, "phase_summary.csv"), index=False)
print("\n=== Q5: RUN RATE BY PHASE ===")
print(phase[["run_rate"]].to_string())

m.drop(columns=["decided_by_runs_or_wkts"]).to_csv(os.path.join(TB, "matches_clean.csv"), index=False)

# ============================================================ 8. CHARTS
BLUE, RED, GREY = "#2E86AB", "#E4572E", "#9E9E9E"

plt.figure(figsize=(6, 4.5))
plt.bar(toss_by_decision.index, toss_by_decision["win_rate"] * 100, color=[BLUE, RED][:len(toss_by_decision)])
plt.axhline(50, color=GREY, linestyle="--")
plt.ylabel("Toss winner's win %")
plt.title(f"Does the toss matter? (overall {p_toss:.0%})")
plt.tight_layout()
plt.savefig(os.path.join(CH, "toss_by_decision.png"), dpi=150)
plt.close()

ax = big.sort_values("win_pct").plot.barh(x="team", y="win_pct", legend=False, figsize=(8, 6), color=BLUE)
ax.axvline(50, color=GREY, linestyle="--")
ax.set_xlabel("Win % (teams with 50+ matches)")
ax.set_ylabel("")
ax.set_title("Win percentage by team")
plt.tight_layout()
plt.savefig(os.path.join(CH, "team_win_pct.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(season["year"], season["field_first_pct"], marker="o", color=RED)
axes[0].set_title("Toss winners choosing to field first (%)")
axes[0].set_ylim(0, 100)
if "avg_first_innings_score" in season:
    axes[1].plot(season["year"], season["avg_first_innings_score"], marker="o", color=BLUE)
    axes[1].set_title("Average first-innings score")
plt.tight_layout()
plt.savefig(os.path.join(CH, "season_trends.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
bat["runs"].head(10)[::-1].plot.barh(ax=axes[0], color=BLUE)
axes[0].set_title("Top 10 run scorers")
bowl["wickets"].head(10)[::-1].plot.barh(ax=axes[1], color=RED)
axes[1].set_title("Top 10 wicket-takers")
for a_ in axes:
    a_.set_ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(CH, "top_players.png"), dpi=150)
plt.close()

plt.figure(figsize=(6, 4.5))
plt.bar(phase.index, phase["run_rate"], color=[BLUE, GREY, RED])
plt.ylabel("Runs per over")
plt.title("Scoring rate by phase")
plt.tight_layout()
plt.savefig(os.path.join(CH, "phase_run_rate.png"), dpi=150)
plt.close()

# ============================================================ 9. KEY FINDINGS
print("\n=== KEY FINDINGS (edit into your README) ===")
print(f"- Toss winner won {p_toss:.1%} of matches (z = {z_toss:.2f}): "
      f"{'a small but significant edge' if abs(z_toss) > 1.96 else 'no clear edge'}.")
print(f"- Chasing teams won {chase_pct:.1%} of decided matches (z = {z_chase:.2f}).")
print(f"- Most successful team (50+ matches): {big.iloc[0]['team']} at {big.iloc[0]['win_pct']}% wins.")
print(f"- Top run scorer: {bat.index[0]} ({int(bat.iloc[0]['runs'])} runs, SR {bat.iloc[0]['strike_rate']}).")
print(f"- Top wicket-taker: {bowl.index[0]} ({int(bowl.iloc[0]['wickets'])} wickets).")
print(f"- Highest-scoring phase: {phase['run_rate'].idxmax()} at {phase['run_rate'].max()} runs per over.")
print(f"- Charts in {CH}/ ; Tableau tables in {TB}/")
