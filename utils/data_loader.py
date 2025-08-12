import pandas as pd
import numpy as np
import requests
import json
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class CricketDataLoader:
    def __init__(self):
        self.base_path = "data/"
        self.api_key = os.getenv("CRICKET_API_KEY", "default_key")
        self.cricsheet_url = "https://cricsheet.org/downloads/"

    def _generate_player_stats(self, players_df):
        """
        Generates detailed, realistic sample statistics for a given DataFrame of players.
        """
        num_players = len(players_df)
        if num_players == 0:
            return players_df

        np.random.seed(42)

        roles = ['Batsman', 'Wicket-keeper', 'Bowler', 'All-rounder']
        role_probabilities = [0.35, 0.15, 0.3, 0.2]
        
        batting_styles = ['Right-handed', 'Left-handed']
        bowling_styles = [
            'Right-arm medium', 'Right-arm off-break', 'Right-arm fast', 
            'Left-arm fast-medium', 'Slow left-arm orthodox', 'Right-arm leg-break', 'Not a bowler'
        ]

        players_df['role'] = np.random.choice(roles, num_players, p=role_probabilities)
        players_df['batting_style'] = np.random.choice(batting_styles, num_players, p=[0.7, 0.3])
        players_df['bowling_style'] = np.random.choice(bowling_styles, num_players)
        
        players_df['recent_form'] = np.random.normal(75, 10, num_players)
        players_df['avg_fantasy_points'] = np.random.normal(40, 8, num_players)
        players_df['credit_value'] = np.random.normal(9, 1, num_players)
        players_df['matches_played'] = np.random.randint(10, 17, num_players)
        players_df['runs_scored'] = np.random.randint(200, 800, num_players)
        players_df['wickets_taken'] = np.random.randint(0, 25, num_players)
        players_df['catches'] = np.random.randint(3, 22, num_players)
        players_df['strike_rate'] = np.random.normal(130, 15, num_players)
        players_df['economy_rate'] = np.random.normal(8.0, 1.5, num_players)
        players_df['consistency_score'] = np.random.normal(0.7, 0.15, num_players)
        
        df_copy = players_df.copy()

        for idx, row in df_copy.iterrows():
            if row['role'] == 'Bowler':
                df_copy.loc[idx, 'runs_scored'] = np.random.randint(50, 200)
                df_copy.loc[idx, 'wickets_taken'] = np.random.randint(10, 25)
                df_copy.loc[idx, 'strike_rate'] = np.random.normal(110, 10)
                df_copy.loc[idx, 'economy_rate'] = np.random.normal(7.2, 1.0)
                df_copy.loc[idx, 'avg_fantasy_points'] += np.random.normal(5, 2)
            elif row['role'] == 'Batsman':
                df_copy.loc[idx, 'runs_scored'] = np.random.randint(400, 800)
                df_copy.loc[idx, 'wickets_taken'] = np.random.randint(0, 3)
                df_copy.loc[idx, 'strike_rate'] = np.random.normal(138, 12)
                df_copy.loc[idx, 'economy_rate'] = np.random.normal(9.5, 2.0)
                df_copy.loc[idx, 'bowling_style'] = 'Not a bowler'
                df_copy.loc[idx, 'avg_fantasy_points'] += np.random.normal(5, 2)
            elif row['role'] == 'All-rounder':
                df_copy.loc[idx, 'runs_scored'] = np.random.randint(300, 600)
                df_copy.loc[idx, 'wickets_taken'] = np.random.randint(8, 20)
                df_copy.loc[idx, 'strike_rate'] = np.random.normal(142, 15)
                df_copy.loc[idx, 'economy_rate'] = np.random.normal(7.8, 1.2)
                df_copy.loc[idx, 'avg_fantasy_points'] += np.random.normal(10, 3)
            else:  # Wicket-keeper
                df_copy.loc[idx, 'runs_scored'] = np.random.randint(350, 750)
                df_copy.loc[idx, 'wickets_taken'] = 0
                df_copy.loc[idx, 'catches'] = np.random.randint(8, 25)
                df_copy.loc[idx, 'strike_rate'] = np.random.normal(140, 12)
                df_copy.loc[idx, 'bowling_style'] = 'Not a bowler'
                df_copy.loc[idx, 'economy_rate'] = 0.0

        df_copy['recent_form'] = np.clip(df_copy['recent_form'], 30, 100)
        df_copy['avg_fantasy_points'] = np.clip(df_copy['avg_fantasy_points'], 20, 70)
        df_copy['credit_value'] = np.clip(df_copy['credit_value'], 7.0, 11.0)
        df_copy['strike_rate'] = np.clip(df_copy['strike_rate'], 80, 180)
        
        non_bowler_mask = df_copy['economy_rate'] == 0.0
        df_copy['economy_rate'] = np.clip(df_copy['economy_rate'], 5.0, 12.0)
        df_copy.loc[non_bowler_mask, 'economy_rate'] = 0.0

        df_copy['consistency_score'] = np.clip(df_copy['consistency_score'], 0.4, 1.0)
        
        for col in ['recent_form', 'avg_fantasy_points', 'credit_value', 'strike_rate', 'economy_rate']:
            df_copy[col] = df_copy[col].round(1)
        df_copy['consistency_score'] = df_copy['consistency_score'].round(2)

        df_copy['player_id'] = range(1, num_players + 1)
        
        return df_copy
        
    def load_ipl_json_data(self, active_since_year=2022):
        """
        Load all IPL match and player data from JSON files, filtering for recently active players.
        """
        import glob
        all_files = glob.glob(os.path.join(self.base_path, 'raw', '*.json'))
        matches = []
        players = {}
        active_players = set()

        for file in all_files:
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    info = data.get('info', {})
                    match_id = os.path.splitext(os.path.basename(file))[0]
                    
                    match_date_str = info.get('dates', [None])[0]
                    if not match_date_str:
                        continue
                    
                    match_date = pd.to_datetime(match_date_str)

                    match_players_info = info.get('players', {})
                    if len(match_players_info.keys()) >= 2:
                        team1, team2 = list(match_players_info.keys())[:2]
                        matches.append({
                            'match_id': match_id,
                            'date': match_date_str,
                            'team1': team1,
                            'team2': team2,
                            'venue': info.get('city', info.get('venue')),
                            'winner': info.get('outcome', {}).get('winner', None),
                            'player_of_match': (info.get('player_of_match') or [None])[0]
                        })

                    if match_date.year >= active_since_year:
                        for team, plist in match_players_info.items():
                            for pname in plist:
                                active_players.add(pname)
            except (json.JSONDecodeError, IndexError):
                print(f"Skipping malformed or incomplete JSON file: {file}")
                continue

        for file in all_files:
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    info = data.get('info', {})
                    match_players_info = info.get('players', {})
                    for team, plist in match_players_info.items():
                        for pname in plist:
                            if pname in active_players and pname not in players:
                                players[pname] = {'player_name': pname, 'team': team}
            except (json.JSONDecodeError, IndexError):
                continue
        
        players_df = pd.DataFrame(list(players.values())).drop_duplicates(subset=['player_name']).reset_index(drop=True)
        matches_df = pd.DataFrame(matches)

        if not players_df.empty:
            players_df = self._generate_player_stats(players_df)
            
        return players_df, matches_df
    
    def load_sample_data(self):
        """
        Load sample data for demonstration.
        """
        players_df = self.create_sample_player_data()
        matches_df = self.create_sample_match_data()
        return players_df, matches_df
    
    def create_sample_player_data(self):
        """
        Create sample player data structure with currently active players.
        """
        players_data = {
            'player_id': range(1, 21),
            'player_name': [
                'Virat Kohli', 'Rohit Sharma', 'MS Dhoni', 'Jasprit Bumrah', 'Hardik Pandya',
                'Rashid Khan', 'KL Rahul', 'Shubman Gill', 'Sunil Narine', 'Jos Buttler',
                'Ravindra Jadeja', 'Pat Cummins', 'Ruturaj Gaikwad', 'Ishan Kishan', 'Mohammed Shami',
                'Yuzvendra Chahal', 'Axar Patel', 'Rishabh Pant', 'Suryakumar Yadav', 'Sanju Samson'
            ],
            'team': [
                'RCB', 'MI', 'CSK', 'MI', 'MI', 'GT', 'LSG', 'GT',
                'KKR', 'RR', 'CSK', 'KKR', 'CSK', 'MI',
                'GT', 'RR', 'DC', 'DC', 'MI', 'RR'
            ],
            'role': [
                'Batsman', 'Batsman', 'Wicket-keeper', 'Bowler', 'All-rounder',
                'Bowler', 'Wicket-keeper', 'Batsman', 'All-rounder', 'Wicket-keeper',
                'All-rounder', 'Bowler', 'Batsman', 'Wicket-keeper', 'Bowler', 
                'Bowler', 'All-rounder', 'Wicket-keeper', 'Batsman', 'Wicket-keeper'
            ],
            'batting_style': [
                'Right-handed', 'Right-handed', 'Right-handed', 'Right-handed', 'Right-handed',
                'Right-handed', 'Right-handed', 'Right-handed', 'Left-handed', 'Right-handed',
                'Left-handed', 'Right-handed', 'Right-handed', 'Left-handed', 'Right-handed',
                'Right-handed', 'Left-handed', 'Left-handed', 'Right-handed', 'Right-handed'
            ],
            'bowling_style': [
                'Right-arm medium', 'Right-arm off-break', 'Right-arm medium', 'Right-arm fast', 'Right-arm fast-medium',
                'Right-arm leg-break', 'None', 'Right-arm off-break', 'Right-arm off-break', 'None',
                'Slow left-arm orthodox', 'Right-arm fast', 'Right-arm off-break', 'None', 'Right-arm fast-medium',
                'Right-arm leg-break', 'Slow left-arm orthodox', 'None', 'Right-arm off-break', 'None'
            ]
        }
        
        np.random.seed(42)
        players_df = pd.DataFrame(players_data)
        
        players_df['recent_form'] = np.random.normal(75, 10, len(players_df))
        players_df['avg_fantasy_points'] = np.random.normal(45, 10, len(players_df))
        players_df['credit_value'] = np.random.normal(9, 0.8, len(players_df))
        players_df['matches_played'] = np.random.randint(12, 17, len(players_df))
        players_df['runs_scored'] = np.random.randint(250, 850, len(players_df))
        players_df['wickets_taken'] = np.random.randint(0, 28, len(players_df))
        players_df['catches'] = np.random.randint(5, 25, len(players_df))
        players_df['strike_rate'] = np.random.normal(140, 15, len(players_df))
        players_df['economy_rate'] = np.random.normal(8.0, 1.5, len(players_df))
        players_df['consistency_score'] = np.random.normal(0.8, 0.1, len(players_df))
        
        for idx, row in players_df.iterrows():
            if row['role'] == 'Bowler':
                players_df.loc[idx, 'runs_scored'] = np.random.randint(50, 200)
                players_df.loc[idx, 'wickets_taken'] = np.random.randint(15, 28)
            elif row['role'] == 'Batsman':
                players_df.loc[idx, 'runs_scored'] = np.random.randint(450, 850)
                players_df.loc[idx, 'wickets_taken'] = np.random.randint(0, 2)
            elif row['role'] == 'All-rounder':
                players_df.loc[idx, 'runs_scored'] = np.random.randint(300, 600)
                players_df.loc[idx, 'wickets_taken'] = np.random.randint(10, 20)
            else:
                players_df.loc[idx, 'runs_scored'] = np.random.randint(350, 750)
                players_df.loc[idx, 'wickets_taken'] = 0

        players_df['recent_form'] = np.clip(players_df['recent_form'], 30, 100).round(1)
        players_df['avg_fantasy_points'] = np.clip(players_df['avg_fantasy_points'], 25, 75).round(1)
        players_df['credit_value'] = np.clip(players_df['credit_value'], 7.0, 11.0).round(1)
        players_df['strike_rate'] = np.clip(players_df['strike_rate'], 100, 190).round(1)
        players_df['economy_rate'] = np.clip(players_df['economy_rate'], 6.0, 12.0).round(1)
        players_df['consistency_score'] = np.clip(players_df['consistency_score'], 0.6, 1.0).round(2)
        
        return players_df

    def create_sample_match_data(self):
        # ... (This function can remain the same)
        teams = ['MI', 'CSK', 'RCB', 'KKR', 'SRH', 'DC', 'RR', 'GT', 'PBKS', 'LSG']
        venues = ['Wankhede Stadium', 'M. Chinnaswamy Stadium', 'Eden Gardens']
        pitch_types = ['Batting-friendly', 'High-scoring', 'Balanced', 'Spin-friendly']
        weather_conditions = ['Clear', 'Cloudy', 'Hot', 'Humid']
        matches_data = []
        for i in range(1, 16):
            team1, team2 = np.random.choice(teams, 2, replace=False)
            matches_data.append({
                'match_id': i,
                'date': (datetime.now() - timedelta(days=30-i)).strftime('%Y-%m-%d'),
                'team1': team1, 'team2': team2, 'venue': np.random.choice(venues),
                'pitch_type': np.random.choice(pitch_types), 'weather': np.random.choice(weather_conditions),
                'winner': np.random.choice([team1, team2])
            })
        return pd.DataFrame(matches_data)

    def get_upcoming_matches(self, days_ahead=7):
        # ... (This function can remain the same)
        teams = ['MI', 'CSK', 'RCB', 'KKR', 'SRH', 'DC', 'RR', 'GT', 'PBKS', 'LSG']
        venues = ['Wankhede Stadium', 'M. Chinnaswamy Stadium', 'Eden Gardens']
        upcoming_matches = []
        for i in range(1, days_ahead + 1):
            if i % 2 == 0: continue
            team1, team2 = np.random.choice(teams, 2, replace=False)
            upcoming_matches.append({
                'match_id': f'upcoming_{i}', 'date': (datetime.now() + timedelta(days=i)).strftime('%Y-%m-%d'),
                'team1': team1, 'team2': team2, 'venue': np.random.choice(venues), 'status': 'upcoming'
            })
        return pd.DataFrame(upcoming_matches)
    
    def save_data(self, players_df, matches_df):
        # ... (This function can remain the same)
        try:
            os.makedirs(self.base_path, exist_ok=True)
            players_df.to_csv(os.path.join(self.base_path, "sample_player_data.csv"), index=False)
            matches_df.to_csv(os.path.join(self.base_path, "sample_match_data.csv"), index=False)
            return True
        except Exception as e:
            print(f"Error saving data: {e}")
            return False

    def get_player_by_id(self, player_id):
        players_df, _ = self.load_sample_data()
        player = players_df[players_df['player_id'] == player_id]
        return player.iloc[0].to_dict() if not player.empty else None

    def get_players_by_team(self, team):
        players_df, _ = self.load_sample_data()
        return players_df[players_df['team'] == team]

    def get_players_by_role(self, role):
        players_df, _ = self.load_sample_data()
        return players_df[players_df['role'] == role]