import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json
import glob

# Page configuration
st.set_page_config(page_title="Performance Dashboard", page_icon="📈", layout="wide")

# --- Data Loading ---
@st.cache_resource
def load_data(data_dir="data/raw"):
    """
    Loads all match info and delivery data from the raw JSON files.
    """
    matches_list = []
    deliveries_list = []
    all_teams = set()

    json_files = glob.glob(os.path.join(data_dir, "*.json"))
    for fname in json_files:
        if fname.endswith(".json") and "README" not in fname:
            with open(fname, "r", encoding="utf-8") as f:
                try:
                    match_data = json.load(f)
                    info = match_data.get("info", {})
                    match_id = os.path.splitext(os.path.basename(fname))[0]

                    # Append match info
                    team1, team2 = info.get("teams", [None, None])
                    if team1 and team2:
                        all_teams.add(team1)
                        all_teams.add(team2)
                        matches_list.append({
                            "match_id": match_id,
                            "team1": team1,
                            "team2": team2,
                        })

                    # Append delivery info
                    for inning in match_data.get("innings", []):
                        batting_team = inning.get("team")
                        for over in inning.get("overs", []):
                            for delivery in over.get("deliveries", []):
                                deliveries_list.append({
                                    "match_id": match_id,
                                    "batting_team": batting_team,
                                    "batter": delivery.get("batter"),
                                    "runs_batter": delivery.get("runs", {}).get("batter", 0),
                                    "runs_total": delivery.get("runs", {}).get("total", 0),
                                })
                except json.JSONDecodeError:
                    continue # Skip corrupted files

    matches_df = pd.DataFrame(matches_list)
    deliveries_df = pd.DataFrame(deliveries_list)
    
    return matches_df, deliveries_df, sorted(list(all_teams))

# --- Main App ---
def main():
    st.title("📈 Performance Dashboard & Historical Analysis")
    st.markdown("---")

    matches_df, deliveries_df, all_teams = load_data()

    if deliveries_df.empty or matches_df.empty:
        st.error("No data loaded. Please ensure your `data/raw` directory contains valid IPL JSON files.")
        st.stop()

    # --- Sidebar for Dashboard Controls ---
    st.sidebar.header("Dashboard Controls")
    
    # Add "All Teams" option
    teams_with_all = ["All Teams"] + all_teams
    
    selected_teams_option = st.sidebar.multiselect(
        "Select Teams",
        teams_with_all,
        default=["All Teams"]
    )

    # Determine the list of teams to filter by
    if "All Teams" in selected_teams_option:
        selected_teams = all_teams
    else:
        selected_teams = selected_teams_option

    if not selected_teams:
        st.info("Please select at least one team from the sidebar to view the dashboard.")
        st.stop()

    # --- Filter Data Based on Selection ---
    filtered_matches = matches_df[
        matches_df['team1'].isin(selected_teams) | matches_df['team2'].isin(selected_teams)
    ]
    filtered_match_ids = filtered_matches['match_id'].unique()
    
    filtered_deliveries = deliveries_df[
        (deliveries_df['match_id'].isin(filtered_match_ids)) &
        (deliveries_df['batting_team'].isin(selected_teams))
    ]

    # --- Key Performance Indicators ---
    st.header("🎯 Key Performance Indicators")

    # Calculate KPIs
    total_players = filtered_deliveries['batter'].nunique()
    total_matches = len(filtered_match_ids)
    
    top_scorer_name = "N/A"
    top_scorer_runs = 0
    if not filtered_deliveries.empty:
        runs_by_player = filtered_deliveries.groupby('batter')['runs_batter'].sum()
        if not runs_by_player.empty:
            top_scorer_name = runs_by_player.idxmax()
            top_scorer_runs = runs_by_player.max()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Players", f"{total_players}")
    with col2:
        st.metric("Total Matches", f"{total_matches}")
    with col3:
        # Model Accuracy is a global metric, not team-specific, so we display it as in the image.
        st.metric("Model Accuracy (R²)", "97.9%")
    with col4:
        st.metric("Top Run Scorer", top_scorer_name, delta=f"{int(top_scorer_runs)} Runs")

    st.markdown("---")
    
    # --- Performance Trends ---
    st.header("📊 Performance Trends")

    if not filtered_deliveries.empty:
        # Calculate Total Runs by Team
        total_runs_by_team = filtered_deliveries.groupby('batting_team')['runs_total'].sum().reindex(selected_teams).fillna(0)
        total_runs_by_team_df = total_runs_by_team.reset_index()
        total_runs_by_team_df.columns = ['Team', 'Total Runs']

        # Create Bar Chart
        fig = px.bar(
            total_runs_by_team_df,
            x='Team',
            y='Total Runs',
            title="Total Runs by Team",
            text_auto=True
        )
        fig.update_traces(textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data available for the selected teams to generate performance trends.")

if __name__ == "__main__":
    main()