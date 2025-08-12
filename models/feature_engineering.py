import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class FeatureEngineer:
    def __init__(self):
        self.player_stats = {}
        self.match_conditions = {}
        
    def calculate_recent_form(self, player_data, matches_data, player_id, last_n_matches=5):
        """
        Calculate recent form based on last N matches
        """
        # This is a simplified calculation - in practice, you'd use actual match data
        recent_performances = np.random.normal(50, 15, last_n_matches)  # Placeholder
        recent_form = np.mean(recent_performances)
        
        # Adjust based on consistency
        consistency_factor = 1 - (np.std(recent_performances) / 100)
        adjusted_form = recent_form * consistency_factor
        
        return max(0, min(100, adjusted_form))
    
    def calculate_matchup_factor(self, player_data, opposition_team, venue):
        """
        Calculate how well a player performs against specific opposition and venue
        """
        # Simplified matchup calculation
        base_factor = 1.0
        
        # Venue factor
        venue_factors = {
            'Wankhede Stadium': 1.1,  # Batting friendly
            'Eden Gardens': 0.9,      # Spin friendly
            'M. Chinnaswamy Stadium': 1.2,  # High scoring
            'Sawai Mansingh Stadium': 0.95,  # Balanced
            'Rajiv Gandhi International': 1.05  # Balanced
        }
        
        venue_factor = venue_factors.get(venue, 1.0)
        
        # Opposition factor (simplified)
        opposition_factors = {
            'MI': 0.95,  # Strong bowling
            'CSK': 1.05,  # Weaker bowling
            'RCB': 1.1,   # Weaker bowling
            'KKR': 0.9,   # Spin heavy
            'SRH': 0.85,  # Strong bowling
            'DC': 1.0,    # Balanced
            'RR': 1.05,   # Weaker bowling
            'GT': 0.9,    # Strong bowling
            'PBKS': 1.1,  # Weaker bowling
            'LSG': 1.0    # Balanced
        }
        
        opposition_factor = opposition_factors.get(opposition_team, 1.0)
        
        return base_factor * venue_factor * opposition_factor
    
    def calculate_pitch_factor(self, player_data, pitch_type):
        """
        Calculate how pitch conditions affect player performance
        """
        role = player_data.get('role', 'Batsman')
        
        pitch_factors = {
            'Batting-friendly': {
                'Batsman': 1.2,
                'Wicket-keeper': 1.15,
                'All-rounder': 1.1,
                'Bowler': 0.8
            },
            'Bowling-friendly': {
                'Batsman': 0.85,
                'Wicket-keeper': 0.9,
                'All-rounder': 1.0,
                'Bowler': 1.3
            },
            'Spin-friendly': {
                'Batsman': 0.9,
                'Wicket-keeper': 0.95,
                'All-rounder': 1.1,
                'Bowler': 1.2
            },
            'High-scoring': {
                'Batsman': 1.25,
                'Wicket-keeper': 1.2,
                'All-rounder': 1.15,
                'Bowler': 0.75
            },
            'Balanced': {
                'Batsman': 1.0,
                'Wicket-keeper': 1.0,
                'All-rounder': 1.0,
                'Bowler': 1.0
            }
        }
        
        return pitch_factors.get(pitch_type, {}).get(role, 1.0)
    
    def calculate_weather_factor(self, weather_condition):
        """
        Calculate weather impact on player performance
        """
        weather_factors = {
            'Clear': 1.0,
            'Cloudy': 0.95,
            'Overcast': 0.9,
            'Rain': 0.8,
            'Hot': 0.95,
            'Humid': 0.9,
            'Windy': 0.85
        }
        
        return weather_factors.get(weather_condition, 1.0)
    
    def calculate_captaincy_factor(self, player_data):
        """
        Calculate bonus for potential captaincy
        """
        # Players with high consistency and recent form get captaincy bonus
        consistency = player_data.get('consistency_score', 0.5)
        recent_form = player_data.get('recent_form', 50)
        
        if consistency > 0.8 and recent_form > 80:
            return 1.5  # High captaincy potential
        elif consistency > 0.7 and recent_form > 70:
            return 1.3  # Good captaincy potential
        elif consistency > 0.6 and recent_form > 60:
            return 1.1  # Moderate captaincy potential
        else:
            return 1.0  # Low captaincy potential
    
    def calculate_injury_risk(self, player_data):
        """
        Calculate injury risk based on recent matches played
        """
        matches_played = player_data.get('matches_played', 0)
        
        if matches_played >= 14:
            return 0.9  # High workload, slight risk
        elif matches_played >= 10:
            return 0.95  # Moderate workload
        else:
            return 1.0  # Fresh player
    
    def calculate_value_factor(self, player_data):
        """
        Calculate value for money factor
        """
        avg_points = player_data.get('avg_fantasy_points', 30)
        credit_value = player_data.get('credit_value', 8.0)
        
        value_ratio = avg_points / credit_value
        
        if value_ratio > 5.0:
            return 1.2  # Excellent value
        elif value_ratio > 4.0:
            return 1.1  # Good value
        elif value_ratio > 3.0:
            return 1.0  # Fair value
        else:
            return 0.9  # Poor value
    
    def create_enhanced_features(self, player_data, match_context):
        """
        Create comprehensive feature set for ML model
        """
        enhanced_features = player_data.copy()
        
        # Extract match context
        opposition = match_context.get('opposition', 'Unknown')
        venue = match_context.get('venue', 'Unknown')
        pitch_type = match_context.get('pitch_type', 'Balanced')
        weather = match_context.get('weather', 'Clear')
        
        # Calculate contextual factors
        matchup_factor = self.calculate_matchup_factor(player_data, opposition, venue)
        pitch_factor = self.calculate_pitch_factor(player_data, pitch_type)
        weather_factor = self.calculate_weather_factor(weather)
        captaincy_factor = self.calculate_captaincy_factor(player_data)
        injury_risk = self.calculate_injury_risk(player_data)
        value_factor = self.calculate_value_factor(player_data)
        
        # Add new features
        enhanced_features['matchup_factor'] = matchup_factor
        enhanced_features['pitch_factor'] = pitch_factor
        enhanced_features['weather_factor'] = weather_factor
        enhanced_features['captaincy_factor'] = captaincy_factor
        enhanced_features['injury_risk'] = injury_risk
        enhanced_features['value_factor'] = value_factor
        
        # Calculate combined impact score
        base_score = player_data.get('avg_fantasy_points', 30)
        enhanced_features['predicted_points'] = (
            base_score * matchup_factor * pitch_factor * weather_factor * 
            captaincy_factor * injury_risk * value_factor
        )
        
        # Calculate role-specific bonuses
        role = player_data.get('role', 'Batsman')
        if role == 'Batsman':
            enhanced_features['role_bonus'] = enhanced_features['strike_rate'] / 100
        elif role == 'Bowler':
            enhanced_features['role_bonus'] = (10 - enhanced_features['economy_rate']) / 10
        elif role == 'All-rounder':
            enhanced_features['role_bonus'] = (enhanced_features['strike_rate'] + 
                                             (10 - enhanced_features['economy_rate']) * 10) / 200
        else:  # Wicket-keeper
            enhanced_features['role_bonus'] = enhanced_features['strike_rate'] / 100
        
        return enhanced_features
    
    def calculate_team_balance_score(self, selected_players):
        """
        Calculate how well-balanced the team is
        """
        roles = [player.get('role', 'Batsman') for player in selected_players]
        role_counts = pd.Series(roles).value_counts()
        
        # Ideal distribution
        ideal_distribution = {
            'Batsman': 4,
            'Bowler': 4,
            'All-rounder': 2,
            'Wicket-keeper': 1
        }
        
        balance_score = 0
        for role, ideal_count in ideal_distribution.items():
            actual_count = role_counts.get(role, 0)
            # Penalty for deviation from ideal
            deviation = abs(actual_count - ideal_count)
            balance_score -= deviation * 0.1
        
        return max(0, 1 + balance_score)
    
    def calculate_team_synergy(self, selected_players):
        """
        Calculate team synergy based on player combinations
        """
        # This is a simplified calculation
        # In practice, you'd analyze historical data to find player combinations
        # that perform well together
        
        teams = [player.get('team', 'Unknown') for player in selected_players]
        team_distribution = pd.Series(teams).value_counts()
        
        # Bonus for good team distribution
        synergy_score = 1.0
        
        # Penalty for too many players from same team
        for team, count in team_distribution.items():
            if count > 7:  # Dream11 allows max 7 from same team
                synergy_score -= (count - 7) * 0.1
        
        return max(0.5, synergy_score)
