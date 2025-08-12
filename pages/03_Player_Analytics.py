import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
import os
from dotenv import load_dotenv
import google.generativeai as genai
import glob
import json

# Load environment variables
load_dotenv()

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import CricketDataLoader

# Configure Gemini API
try:
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    gemini_model = genai.GenerativeModel('gemini-1.5-flash')
except Exception:
    st.error("Gemini API key not configured. Please check your .env file.")
    gemini_model = None

# --- Data Loading and Processing Functions ---

@st.cache_data
def load_deliveries_data(data_dir="data/raw"):
    """
    Loads and processes all ball-by-ball data from raw JSON files.
    """
    all_deliveries = []
    json_files = glob.glob(os.path.join(data_dir, "*.json"))

    for file_path in json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                match_id = os.path.splitext(os.path.basename(file_path))[0]
                match_date = data.get('info', {}).get('dates', [None])[0]

                for inning in data.get('innings', []):
                    for over in inning.get('overs', []):
                        for delivery in over.get('deliveries', []):
                            delivery_info = {
                                'match_id': match_id,
                                'date': match_date,
                                'batter': delivery.get('batter'),
                                'bowler': delivery.get('bowler'),
                                'non_striker': delivery.get('non_striker'),
                                'runs_batter': delivery.get('runs', {}).get('batter', 0),
                                'runs_extras': delivery.get('runs', {}).get('extras', 0),
                                'runs_total': delivery.get('runs', {}).get('total', 0),
                                'wicket_player_out': None,
                                'wicket_kind': None
                            }
                            if 'wickets' in delivery:
                                wicket = delivery['wickets'][0]
                                delivery_info['wicket_player_out'] = wicket.get('player_out')
                                delivery_info['wicket_kind'] = wicket.get('kind')
                            
                            all_deliveries.append(delivery_info)
        except Exception:
            continue # Skip corrupted or malformed files

    df = pd.DataFrame(all_deliveries)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    return df

@st.cache_data
def get_player_stats(player_name, deliveries_df):
    """Calculate comprehensive player statistics from real deliveries data"""
    if deliveries_df.empty:
        return {
            "overview": {"Role": "Unknown"},
            "batting": {"Runs": 0, "Average": 0, "Strike Rate": 0, "50s": 0, "100s": 0, "Best": 0, "Matches": 0},
            "bowling": {"Wickets": 0, "Economy": 0, "Overs": 0},
        }

    # Batting Stats
    batting_df = deliveries_df[deliveries_df['batter'] == player_name]
    total_runs = int(batting_df['runs_batter'].sum())
    num_matches_batted = batting_df['match_id'].nunique()
    avg_runs = total_runs / num_matches_batted if num_matches_batted > 0 else 0
    
    # Exclude non-legal deliveries for strike rate
    balls_faced = batting_df.shape[0]
    strike_rate = (total_runs / balls_faced) * 100 if balls_faced > 0 else 0
    
    runs_per_match = batting_df.groupby('match_id')['runs_batter'].sum()
    fifties = int((runs_per_match >= 50).sum())
    hundreds = int((runs_per_match >= 100).sum())
    best_innings = int(runs_per_match.max()) if not runs_per_match.empty else 0

    # Bowling Stats
    bowling_df = deliveries_df[deliveries_df['bowler'] == player_name]
    # Bowler gets credit for wickets, excluding run outs
    total_wickets = int(bowling_df[bowling_df['wicket_kind'].notna() & (bowling_df['wicket_kind'] != 'run out')].shape[0])
    runs_conceded = int(bowling_df['runs_total'].sum())
    balls_bowled = bowling_df.shape[0]
    overs_bowled = balls_bowled / 6
    economy_rate = runs_conceded / overs_bowled if overs_bowled > 0 else 0
    
    # Role determination based on performance
    if total_wickets > 15 and total_runs > 500:
        role = "All-rounder"
    elif total_wickets > 20:
        role = "Bowler"
    elif total_runs > 1000:
        role = "Batsman"
    else:
        role = "Player"

    return {
        "overview": {"Role": role},
        "batting": {
            "Runs": total_runs, "Average": avg_runs, "Strike Rate": strike_rate, 
            "50s": fifties, "100s": hundreds, "Best": best_innings, "Matches": num_matches_batted
        },
        "bowling": {
            "Wickets": total_wickets, "Economy": economy_rate, "Overs": overs_bowled
        },
    }

def get_ai_summary(player1_name, player1_stats, player2_name, player2_stats):
    """Generate AI-powered comparison summary"""
    if not gemini_model:
        return "AI model not available. Please configure your Gemini API key."
        
    prompt = (
        f"You are a cricket analyst. Compare the IPL careers of {player1_name} and {player2_name}. "
        f"{player1_name}'s stats: Batting - {player1_stats['batting']}, Bowling - {player1_stats['bowling']}. "
        f"{player2_name}'s stats: Batting - {player2_stats['batting']}, Bowling - {player2_stats['bowling']}. "
        f"Based on these statistics, provide a concise, expert summary of who had a better overall IPL career and why. "
        f"Highlight their key strengths and provide insights in 2-3 paragraphs."
    )
    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Could not generate AI summary. Error: {e}"

# --- Main App ---
st.set_page_config(page_title="Player Analytics", page_icon="⚡", layout="wide")

# --- Data Loading ---
@st.cache_resource
def load_data():
    """Load and prepare all necessary data for the application"""
    try:
        deliveries_df = load_deliveries_data()
        
        if deliveries_df.empty:
            st.error("No delivery data found. Please check the 'data/raw' directory.")
            return pd.DataFrame(), pd.DataFrame(), []

        # Get all unique players from the deliveries data
        all_batters = deliveries_df['batter'].unique()
        all_bowlers = deliveries_df['bowler'].unique()
        all_players = sorted(list(set(all_batters) | set(all_bowlers)))
        
        return deliveries_df, all_players
        
    except Exception as e:
        st.error(f"A critical error occurred during data loading: {e}")
        return pd.DataFrame(), []

# Load data
deliveries_df, all_players = load_data()


# --- UI Sidebar ---
st.sidebar.header("Analytics Mode")
analysis_mode = st.sidebar.radio("Choose Analysis Type", ["Compare Two Players", "Individual Player Deep Dive"])

# --- UI for Player Comparison ---
if analysis_mode == "Compare Two Players":
    st.title("⚡ Player Comparison Analytics")
    st.sidebar.header("Select Players to Compare")
    
    if not all_players:
        st.error("No players available for comparison. Please check your data source.")
        st.stop()
    
    # Set default players for a better initial view
    p1_default_index = all_players.index('V Kohli') if 'V Kohli' in all_players else 0
    p2_default_index = all_players.index('JJ Bumrah') if 'JJ Bumrah' in all_players else 1

    player1 = st.sidebar.selectbox("Select Player 1", all_players, index=p1_default_index)
    player2 = st.sidebar.selectbox("Select Player 2", all_players, index=p2_default_index)

    if player1 == player2:
        st.warning("Please select two different players for comparison.")
    else:
        player1_stats = get_player_stats(player1, deliveries_df)
        player2_stats = get_player_stats(player2, deliveries_df)
        
        st.header(f"Head-to-Head: {player1} vs {player2}")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader(f"👤 {player1}")
            st.metric("Role", player1_stats["overview"]["Role"])
        with col2:
            st.subheader(f"👤 {player2}")
            st.metric("Role", player2_stats["overview"]["Role"])

        st.subheader("🏏 Batting Performance")
        b_col1, b_col2, b_col3, b_col4, b_col5, b_col6 = st.columns(6)
        b_col1.metric(f"{player1} Runs", f"{player1_stats['batting']['Runs']:,}")
        b_col2.metric(f"{player1} Average", f"{player1_stats['batting']['Average']:.2f}")
        b_col3.metric(f"{player1} Strike Rate", f"{player1_stats['batting']['Strike Rate']:.2f}")
        b_col4.metric(f"{player2} Runs", f"{player2_stats['batting']['Runs']:,}")
        b_col5.metric(f"{player2} Average", f"{player2_stats['batting']['Average']:.2f}")
        b_col6.metric(f"{player2} Strike Rate", f"{player2_stats['batting']['Strike Rate']:.2f}")

        st.subheader("🎯 Bowling Performance")
        bo_col1, bo_col2, bo_col3, bo_col4 = st.columns(4)
        bo_col1.metric(f"{player1} Wickets", f"{player1_stats['bowling']['Wickets']:,}")
        bo_col2.metric(f"{player1} Economy", f"{player1_stats['bowling']['Economy']:.2f}")
        bo_col3.metric(f"{player2} Wickets", f"{player2_stats['bowling']['Wickets']:,}")
        bo_col4.metric(f"{player2} Economy", f"{player2_stats['bowling']['Economy']:.2f}")
        
        st.header("📊 Visual Comparison")
        
        # Create radar chart with proper scaling
        fig_radar = go.Figure()
        
        p1_bat_avg = min(player1_stats['batting']['Average'], 60)
        p1_sr = min(player1_stats['batting']['Strike Rate'], 200)
        p1_wickets = min(player1_stats['bowling']['Wickets'], 30) # Use wickets per season if available
        p1_economy = max(0, 12 - player1_stats['bowling']['Economy']) if player1_stats['bowling']['Economy'] > 0 else 0
        
        p2_bat_avg = min(player2_stats['batting']['Average'], 60)
        p2_sr = min(player2_stats['batting']['Strike Rate'], 200)
        p2_wickets = min(player2_stats['bowling']['Wickets'], 30)
        p2_economy = max(0, 12 - player2_stats['bowling']['Economy']) if player2_stats['bowling']['Economy'] > 0 else 0
        
        fig_radar.add_trace(go.Scatterpolar(
            r=[p1_bat_avg, p1_sr, p1_wickets, p1_economy], 
            theta=['Batting Avg', 'Strike Rate', 'Wickets', 'Economy (Lower is Better)'], 
            fill='toself', name=player1
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=[p2_bat_avg, p2_sr, p2_wickets, p2_economy], 
            theta=['Batting Avg', 'Strike Rate', 'Wickets', 'Economy (Lower is Better)'], 
            fill='toself', name=player2
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 60])), 
            showlegend=True, title="Overall Performance Radar"
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        st.header("🤖 AI-Generated Career Summary")
        if st.button("Generate AI Summary"):
            with st.spinner("Analyzing careers..."):
                summary = get_ai_summary(player1, player1_stats, player2, player2_stats)
                st.markdown(summary)

# --- UI for Individual Player Analysis ---
elif analysis_mode == "Individual Player Deep Dive":
    st.title("⚡ Individual Player Deep Dive")
    st.sidebar.header("Select a Player")
    
    if not all_players:
        st.error("No players available for analysis. Please check your data.")
        st.stop()
    
    p_default_index = all_players.index('MS Dhoni') if 'MS Dhoni' in all_players else 0
    selected_player = st.sidebar.selectbox("Player", all_players, index=p_default_index)
    
    player_data = get_player_stats(selected_player, deliveries_df)

    st.header(f"🔍 Analysis for: {selected_player}")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Role", player_data["overview"]["Role"])
    col2.metric("Total Runs", f"{player_data['batting']['Runs']:,}")
    col3.metric("Total Wickets", f"{player_data['bowling']['Wickets']:,}")
        
    st.markdown("---")
    
    bat_tab, bowl_tab = st.tabs(["🏏 Batting Deep Dive", "🎯 Bowling Deep Dive"])
    
    with bat_tab:
        st.subheader("Batting Performance Breakdown")
        b_col1, b_col2, b_col3, b_col4, b_col5 = st.columns(5)
        b_col1.metric("Average", f"{player_data['batting']['Average']:.2f}")
        b_col2.metric("Strike Rate", f"{player_data['batting']['Strike Rate']:.2f}")
        b_col3.metric("50s", f"{player_data['batting']['50s']}")
        b_col4.metric("100s", f"{player_data['batting']['100s']}")
        b_col5.metric("Best Score", f"{player_data['batting']['Best']}")

        player_batting_df = deliveries_df[deliveries_df['batter'] == selected_player]
        if not player_batting_df.empty and 'date' in player_batting_df.columns:
            runs_per_season = player_batting_df.groupby(player_batting_df['date'].dt.year)['runs_batter'].sum()
            if not runs_per_season.empty:
                fig_batting_season = px.bar(
                    x=runs_per_season.index, y=runs_per_season.values,
                    title=f"{selected_player} - Runs per Season",
                    labels={'x': 'Season', 'y': 'Total Runs'}
                )
                st.plotly_chart(fig_batting_season, use_container_width=True)
            else:
                st.info("No seasonal batting data available for this player.")
        else:
            st.info(f"No batting data found for {selected_player}")
            
    with bowl_tab:
        st.subheader("Bowling Performance Breakdown")
        if player_data['bowling']['Overs'] > 0:
            bo_col1, bo_col2 = st.columns(2)
            bo_col1.metric("Economy Rate", f"{player_data['bowling']['Economy']:.2f}")
            bo_col2.metric("Total Wickets", f"{player_data['bowling']['Wickets']}")

            player_bowling_df = deliveries_df[deliveries_df['bowler'] == selected_player]
            if not player_bowling_df.empty and 'date' in player_bowling_df.columns:
                wickets_per_season = player_bowling_df[player_bowling_df['wicket_kind'].notna()].groupby(
                    player_bowling_df['date'].dt.year
                )['wicket_kind'].count()
                
                if not wickets_per_season.empty:
                    fig_bowling_season = px.line(
                        x=wickets_per_season.index, y=wickets_per_season.values,
                        title=f"{selected_player} - Wickets per Season",
                        labels={'x': 'Season', 'y': 'Total Wickets'}, markers=True
                    )
                    st.plotly_chart(fig_bowling_season, use_container_width=True)
                else:
                    st.info("No seasonal bowling data available for this player.")
            else:
                st.info(f"No bowling data found for {selected_player}")
        else:
            st.info(f"{selected_player} has not bowled significantly according to available data.")