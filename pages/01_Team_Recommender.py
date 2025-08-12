import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime
import random
import openai
from dotenv import load_dotenv
load_dotenv()
import os
import requests

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import CricketDataLoader
from utils.dream11_constraints import Dream11Constraints
from utils.explainability import ExplainabilityEngine
from models.ml_models import CricketMLModel
from models.feature_engineering import FeatureEngineer
from models.team_optimizer import Dream11TeamOptimizer

# Page configuration
st.set_page_config(page_title="Team Recommender", page_icon="🏏", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .team-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #ddd;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .player-card {
        background: #f8f9fa;
        padding: 0.8rem;
        border-radius: 8px;
        border-left: 4px solid #2E8B57;
        margin: 0.3rem 0;
    }
    
    .captain-card {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
    }
    
    .vice-captain-card {
        background: #d1ecf1;
        border-left: 4px solid #17a2b8;
    }
    
    .metric-highlight {
        background: linear-gradient(90deg, #2E8B57 0%, #228B22 100%);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        margin: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize components
@st.cache_resource
def initialize_components():
    data_loader = CricketDataLoader()
    constraints = Dream11Constraints()
    feature_engineer = FeatureEngineer()
    optimizer = Dream11TeamOptimizer()
    
    players_df, matches_df = data_loader.load_sample_data()
    
    ml_model = CricketMLModel()
    training_results = ml_model.train_model(players_df)
    
    return data_loader, constraints, feature_engineer, optimizer, ml_model, players_df, matches_df, training_results

def generate_team_recommendations(players_df, match_context, ml_model, feature_engineer, optimizer, constraints):
    st.session_state.recommended_teams = []
    with st.spinner("Predicting player points for active players..."):
        players_to_predict = players_df.copy()
        predicted_points = ml_model.predict(players_to_predict)
        players_to_predict['predicted_points'] = predicted_points

    with st.spinner("Optimizing team selection..."):
        optimized_team = optimizer.optimize_team_linear_programming(players_to_predict, players_to_predict['predicted_points'])
        
        if optimized_team and optimized_team.get('selected_players') and len(optimized_team['selected_players']) == 11:
            captain, vice_captain = optimizer.select_captain_and_vice_captain(optimized_team['selected_players'])
            optimized_team['captain'] = captain
            optimized_team['vice_captain'] = vice_captain
            st.session_state.recommended_teams.append(optimized_team)
        else:
            st.warning("Could not generate an optimal team with LP. Trying greedy approach...")
            greedy_team = optimizer.optimize_team_greedy(players_to_predict, players_to_predict['predicted_points'])
            if greedy_team and greedy_team.get('selected_players') and len(greedy_team['selected_players']) == 11:
                captain, vice_captain = optimizer.select_captain_and_vice_captain(greedy_team['selected_players'])
                greedy_team['captain'] = captain
                greedy_team['vice_captain'] = vice_captain
                st.session_state.recommended_teams.append(greedy_team)
            else:
                st.error("Failed to generate a valid 11-player team. The player pool may be too small or constraints too strict.")

def display_team_recommendations(recommended_teams, constraints):
    st.subheader("🏆 Recommended Dream11 Team")
    
    team = recommended_teams[0]
    selected_players = team.get('selected_players', [])
    captain = team.get('captain')
    vice_captain = team.get('vice_captain')
    
    cols = st.columns(2)
    col_idx = 0
    role_order = {'Wicket-keeper': 0, 'Batsman': 1, 'All-rounder': 2, 'Bowler': 3}
    sorted_players = sorted(selected_players, key=lambda p: role_order.get(p['role'], 4))
    
    for player in sorted_players:
        card_class = "player-card"
        role_icon = "🧤" if player['role'] == 'Wicket-keeper' else "🏏" if player['role'] == 'Batsman' else "🔄" if player['role'] == 'All-rounder' else "🎯"
        captain_tag = ""
        if captain and player.get('player_id') == captain.get('player_id'):
            card_class += " captain-card"
            captain_tag = " **(C)**"
        elif vice_captain and player.get('player_id') == vice_captain.get('player_id'):
            card_class += " vice-captain-card"
            captain_tag = " **(VC)**"

        with cols[col_idx % 2]:
            st.markdown(f"""
            <div class="{card_class}">
                <b>{role_icon} {player['player_name']}{captain_tag}</b> ({player['team']})<br>
                <small>Credits: {player['credit_value']:.1f} | Pred. Points: {player.get('predicted_points', 0):.1f}</small>
            </div>
            """, unsafe_allow_html=True)
        col_idx += 1

def calculate_team_balance_score(selected_players):
    if not selected_players or len(selected_players) != 11:
        return 0
    
    role_counts = pd.Series([p['role'] for p in selected_players]).value_counts()
    
    ideal_distribution = {'Batsman': 4, 'Bowler': 4, 'All-rounder': 2, 'Wicket-keeper': 1}
    balance_score = 10.0
    
    for role, ideal_count in ideal_distribution.items():
        actual_count = role_counts.get(role, 0)
        deviation = abs(actual_count - ideal_count)
        balance_score -= deviation * 1.5
    
    team_counts = pd.Series([p['team'] for p in selected_players]).value_counts()
    if len(team_counts) == 2:
        team_deviation = abs(team_counts.iloc[0] - team_counts.iloc[1])
        if team_deviation > 3:
            balance_score -= (team_deviation - 3) * 0.5
            
    return max(0, round(balance_score, 1))

# Add this function for LLM explanation (replace with OpenAI API call in production)
def get_ai_explanation(team, context):
    team_names = ', '.join([p['player_name'] for p in team])
    prompt = (
    f"You are an expert fantasy cricket analyst. Given the following team: {team_names}, "
    f"recommended for the match between {context['team1']} and {context['team2']} on {context['date']}, "
    f"provide a detailed breakdown of why this team is considered optimal. "
    f"Evaluate each player's recent form, performance in similar conditions, role in the team (batsman, bowler, all-rounder, keeper), "
    f"match venue factors, and head-to-head stats if relevant. "
    f"Also highlight any captain or vice-captain strategy based on expected fantasy points. "
    f"Structure the explanation clearly, using bullet points if needed."
)

    
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    headers = {
        "Content-Type": "application/json"
    }
    params = {
        "key": os.getenv('GEMINI_API_KEY')
    }
    data = {
        "contents": [
            {
                "parts": [{"text": prompt}]
            }
        ]
    }
    
    try:
        response = requests.post(url, headers=headers, params=params, json=data)
        
        if response.status_code == 200:
            result = response.json()
            if 'candidates' in result and len(result['candidates']) > 0:
                return result['candidates'][0]['content']['parts'][0]['text'].strip()
            else:
                return "Error: Unexpected response format from AI service."
        elif response.status_code == 429:
            return "⚠️ Rate limit exceeded. You've hit the free tier quota for Gemini API. Please wait a few minutes or upgrade your plan."
        elif response.status_code == 401:
            return "❌ API key error. Please check your GEMINI_API_KEY in the .env file."
        elif response.status_code == 403:
            return "❌ Access denied. Please check your API key permissions and billing status."
        else:
            error_data = response.json() if response.content else {}
            error_msg = error_data.get('error', {}).get('message', 'Unknown error')
            return f"❌ API Error ({response.status_code}): {error_msg}"
            
    except requests.exceptions.RequestException as e:
        return f"❌ Network error: {str(e)}"
    except Exception as e:
        return f"❌ Unexpected error: {str(e)}"

# Main app
def main():
    st.title("🏏 AI Team Recommendation")
    st.markdown("---")
    
    data_loader, constraints, feature_engineer, optimizer, ml_model, _, _, _ = initialize_components()
    
    if 'recommended_teams' not in st.session_state:
        st.session_state.recommended_teams = []

    # Load data once and filter for active players
    all_players_master, all_matches_master = data_loader.load_ipl_json_data(active_since_year=2022)
    
    unique_teams = sorted(all_players_master['team'].unique())
    
    st.subheader("Match Selection")
    col1, col2, col3 = st.columns(3)
    with col1:
        if not unique_teams:
            st.error("No active teams found. Please check data/raw folder and the 'active_since_year' filter in the code.")
            return
        team1 = st.selectbox("Select Team 1", unique_teams, index=0, key="team1")
    with col2:
        team2_options = [t for t in unique_teams if t != team1]
        team2 = st.selectbox("Select Team 2", team2_options, index=1 if len(team2_options) > 1 else 0, key="team2")
    with col3:
        min_date = datetime(2008, 1, 1)
        max_date = datetime(2025, 12, 31)
        
        selected_date = st.date_input(
            "Select Match Date",
            value=datetime(2024, 5, 26),
            min_value=min_date,
            max_value=max_date,
            key="match_date_input"
        )

    if st.button("Generate Optimal Team", type="primary") or st.session_state.get('regenerate_team', False):
        all_matches_master['date'] = pd.to_datetime(all_matches_master['date'], errors='coerce')
        match_row = all_matches_master[
            (
                ((all_matches_master['team1'] == team1) & (all_matches_master['team2'] == team2)) |
                ((all_matches_master['team1'] == team2) & (all_matches_master['team2'] == team1))
            ) & 
            (all_matches_master['date'].dt.date == selected_date)
        ]
        if not match_row.empty:
            available_players = all_players_master[all_players_master['team'].isin([team1, team2])].copy()
            generate_team_recommendations(available_players, {'team1': team1, 'team2': team2, 'date': selected_date.strftime('%Y-%m-%d')}, ml_model, feature_engineer, optimizer, constraints)
            # Save the recommended team for explanation
            if st.session_state.recommended_teams:
                st.session_state['last_team'] = st.session_state.recommended_teams[0]['selected_players']
                st.session_state['last_context'] = {'team1': team1, 'team2': team2, 'date': selected_date.strftime('%Y-%m-%d')}
                st.session_state['last_explanation'] = get_ai_explanation(st.session_state['last_team'], st.session_state['last_context'])
        else:
            st.error(f"No historical match was found between {team1} and {team2} on {selected_date.strftime('%Y-%m-%d')}")
            st.session_state.recommended_teams = []

    # Display team recommendations first
    if st.session_state.recommended_teams:
        display_team_recommendations(st.session_state.recommended_teams, constraints)
        
        st.markdown("---")
        st.subheader("Team Balance Score (0-10)")
        selected_players = st.session_state.recommended_teams[0].get('selected_players', [])
        balance_score = calculate_team_balance_score(selected_players)
        
        st.progress(balance_score / 10)
        st.markdown(f"<h3 style='text-align: center; color: #2E8B57;'>{balance_score} / 10</h3>", unsafe_allow_html=True)
        st.info("A score of 7.5 or higher indicates a well-balanced team across roles and team combinations.")
        
        st.markdown("---")
        
        # Display AI explanation after team recommendations
        if st.session_state.get('last_team'):
            st.subheader("🤖 AI Explanation for Recommended Team")
            with st.spinner("Generating AI explanation..."):
                st.info(st.session_state.get('last_explanation', ''))
            
            if st.button("🔄 Regenerate Team & Explanation"):
                # Shuffle players and regenerate explanation (simulate new team)
                new_team = random.sample(st.session_state['last_team'], len(st.session_state['last_team']))
                st.session_state['last_team'] = new_team
                with st.spinner("Generating AI explanation..."):
                    st.session_state['last_explanation'] = get_ai_explanation(new_team, st.session_state['last_context'])
                st.session_state['regenerate_team'] = True
                st.rerun()
            else:
                st.session_state['regenerate_team'] = False

if __name__ == "__main__":
    main()