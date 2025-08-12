import streamlit as st
import pandas as pd
import numpy as np
import os
import json
from collections import defaultdict

# Page configuration
st.set_page_config(page_title="Team Comparison", page_icon="🔗", layout="wide")

st.title("Team Comparison")

# --- Data Loading ---
@st.cache_resource

def load_all_matches(data_dir="data/raw"):
    matches = []
    for fname in os.listdir(data_dir):
        if fname.endswith(".json") and fname != "README.txt":
            with open(os.path.join(data_dir, fname), "r", encoding="utf-8") as f:
                matches.append(json.load(f))
    return matches

matches = load_all_matches()

# --- Team List ---
all_teams = set()
for match in matches:
    for t in match["info"]["teams"]:
        all_teams.add(t)
all_teams = sorted(all_teams)

# --- Sidebar Team Selection ---
col1, col2 = st.columns(2)
with col1:
    team1 = st.selectbox("Select Team:", all_teams, index=0)
with col2:
    team2 = st.selectbox("Select Opponent:", [t for t in all_teams if t != team1], index=0)

if team1 == team2:
    st.warning("Please select two different teams.")
    st.stop()

# --- Head-to-Head Filtering ---
h2h_matches = [m for m in matches if set([team1, team2]) == set(m["info"]["teams"])]

st.markdown(f"**Head-to-Head Analysis: {team1} vs {team2}**")
st.markdown(f"Matches Played Between {team1} and {team2}: {len(h2h_matches)}")

# --- Statistics Calculation ---
def get_playoff_and_final_years(team, all_matches):
    playoff_years = set()
    final_years = set()
    finals_won_years = set()
    for m in all_matches:
        info = m["info"]
        season = info.get("season")
        stage = info.get("event", {}).get("stage", "")
        outcome = info.get("outcome", {})
        winner = outcome.get("winner")
        if team in info["teams"]:
            if stage and ("Qualifier" in stage or "Eliminator" in stage or "Final" in stage):
                playoff_years.add(str(season))
            if stage and "Final" in stage:
                final_years.add(str(season))
                if winner == team:
                    finals_won_years.add(str(season))
    return sorted(playoff_years), sorted(final_years), sorted(finals_won_years)

def team_stats(team, opponent, h2h_matches, all_matches):
    wins = 0
    losses = 0
    run_rates = []
    wickets = []
    scores = []
    score_years = []
    for m in h2h_matches:
        info = m["info"]
        season = info.get("season")
        outcome = info.get("outcome", {})
        winner = outcome.get("winner")
        if winner == team:
            wins += 1
        elif winner == opponent:
            losses += 1
        # Innings stats (ignore super overs)
        main_innings_count = 0
        for inn in m.get("innings", []):
            if inn["team"] == team:
                if main_innings_count >= 1:
                    continue
                main_innings_count += 1
                runs = 0
                balls = 0
                wkts = 0
                for over in inn["overs"]:
                    for d in over["deliveries"]:
                        runs += d["runs"]["total"]
                        balls += 1
                        if "wickets" in d:
                            wkts += len(d["wickets"])
                if balls > 0:
                    run_rate = runs / (balls / 6)
                    run_rates.append(run_rate)
                    wickets.append(wkts)
                    scores.append(runs)
                    score_years.append(str(season))
    playoff_years, final_years, finals_won_years = get_playoff_and_final_years(team, all_matches)
    return {
        "wins": wins,
        "losses": losses,
        "avg_run_rate": np.mean(run_rates) if run_rates else 0,
        "avg_wickets": np.mean(wickets) if wickets else 0,
        "playoff_years": playoff_years,
        "final_years": final_years,
        "finals_won_years": finals_won_years,
        "scores": scores,
        "score_years": score_years
    }

team1_stats = team_stats(team1, team2, h2h_matches, matches)
tean2_stats = team_stats(team2, team1, h2h_matches, matches)

# --- Display Statistics ---
st.markdown("---")
col1, col2 = st.columns(2)

with col1:
    st.markdown(f"## {team1} Statistics")
    st.write(f"Wins: {team1_stats['wins']}")
    st.write(f"Losses: {team1_stats['losses']}")
    st.write(f"Average Run Rate: {team1_stats['avg_run_rate']:.2f}")
    st.write(f"Average Wickets Taken: {team1_stats['avg_wickets']:.2f}")
    st.write(f"Qualified for Playoffs in: {', '.join(map(str, team1_stats['playoff_years'])) if team1_stats['playoff_years'] else 'None'}")
    st.write(f"Reached Finals in: {', '.join(map(str, team1_stats['final_years'])) if team1_stats['final_years'] else 'None'}")
    st.write(f"Finals Won: {', '.join(map(str, team1_stats['finals_won_years'])) if team1_stats['finals_won_years'] else 'None'}")
    if team1_stats['scores']:
        st.write(f"Highest Score: {max(team1_stats['scores'])}")
        st.write(f"Lowest Score: {min(team1_stats['scores'])}")
        st.write(f"Average Score: {np.mean(team1_stats['scores']):.2f}")

with col2:
    st.markdown(f"## {team2} Statistics")
    st.write(f"Wins: {tean2_stats['wins']}")
    st.write(f"Losses: {tean2_stats['losses']}")
    st.write(f"Average Run Rate: {tean2_stats['avg_run_rate']:.2f}")
    st.write(f"Average Wickets Taken: {tean2_stats['avg_wickets']:.2f}")
    st.write(f"Qualified for Playoffs in: {', '.join(map(str, tean2_stats['playoff_years'])) if tean2_stats['playoff_years'] else 'None'}")
    st.write(f"Reached Finals in: {', '.join(map(str, tean2_stats['final_years'])) if tean2_stats['final_years'] else 'None'}")
    st.write(f"Finals Won: {', '.join(map(str, tean2_stats['finals_won_years'])) if tean2_stats['finals_won_years'] else 'None'}")
    if tean2_stats['scores']:
        st.write(f"Highest Score: {max(tean2_stats['scores'])}")
        st.write(f"Lowest Score: {min(tean2_stats['scores'])}")
        st.write(f"Average Score: {np.mean(tean2_stats['scores']):.2f}")

# --- Bar Chart: Wins, Finals Won, Playoff Appearances ---
import plotly.graph_objects as go
bar1_fig = go.Figure(data=[
    go.Bar(name=team1, x=["Total Wins", "Final Wins", "Playoff Apps"], y=[team1_stats['wins'], len(team1_stats['finals_won_years']), len(team1_stats['playoff_years'])]),
    go.Bar(name=team2, x=["Total Wins", "Final Wins", "Playoff Apps"], y=[tean2_stats['wins'], len(tean2_stats['finals_won_years']), len(tean2_stats['playoff_years'])])
])
bar1_fig.update_layout(barmode='group', title="Wins, Finals Won, Playoff Appearances", yaxis_title="Count")
st.plotly_chart(bar1_fig, use_container_width=True)

# --- Bar Chart: Avg Score, Run Rate, Wickets ---
bar2_fig = go.Figure(data=[
    go.Bar(name=team1, x=["Avg Score", "Run Rate", "Wickets"], y=[np.mean(team1_stats['scores']) if team1_stats['scores'] else 0, team1_stats['avg_run_rate'], team1_stats['avg_wickets']]),
    go.Bar(name=team2, x=["Avg Score", "Run Rate", "Wickets"], y=[np.mean(tean2_stats['scores']) if tean2_stats['scores'] else 0, tean2_stats['avg_run_rate'], tean2_stats['avg_wickets']])
])
bar2_fig.update_layout(barmode='group', title="Avg Score, Run Rate, Wickets", yaxis_title="Value")
st.plotly_chart(bar2_fig, use_container_width=True)

# --- Pie Chart: Win/Loss % in H2H ---
total_h2h = team1_stats['wins'] + tean2_stats['wins']
pie_fig = go.Figure(data=[
    go.Pie(labels=[team1, team2], values=[team1_stats['wins'], tean2_stats['wins']], hole=0.4)
])
pie_fig.update_layout(title="Win % in H2H Matches")
st.plotly_chart(pie_fig, use_container_width=True)

# --- Scatter Plot: Run Rate vs. Score per Match ---
scatter_fig = go.Figure()
# Team 1
scatter_fig.add_trace(go.Scatter(
    x=team1_stats['scores'],
    y=[team1_stats['avg_run_rate']]*len(team1_stats['scores']),
    mode='markers',
    name=team1,
    marker=dict(size=10, color='blue', opacity=0.7)
))
# Team 2
scatter_fig.add_trace(go.Scatter(
    x=tean2_stats['scores'],
    y=[tean2_stats['avg_run_rate']]*len(tean2_stats['scores']),
    mode='markers',
    name=team2,
    marker=dict(size=10, color='orange', opacity=0.7)
))
scatter_fig.update_layout(title="Run Rate vs. Score per Match (H2H)", xaxis_title="Score", yaxis_title="Run Rate")
st.plotly_chart(scatter_fig, use_container_width=True) 