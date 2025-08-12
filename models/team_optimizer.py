import pandas as pd
import numpy as np
from pulp import LpMaximize, LpProblem, LpVariable, lpSum, LpStatus, value
import itertools

class Dream11TeamOptimizer:
    def __init__(self):
        self.constraints = {
            'total_players': 11,
            'max_budget': 100,
            'player_categories': {
                'Wicket-keeper': {'min': 1, 'max': 8},
                'Batsman': {'min': 1, 'max': 8},
                'All-rounder': {'min': 1, 'max': 8},
                'Bowler': {'min': 1, 'max': 8}
            },
            'max_from_one_team': 10,
            'min_from_each_team': 1
        }
    
    def optimize_team_linear_programming(self, players_df, predicted_points):
        """
        Use Linear Programming to find optimal team
        """
        # Create the problem
        prob = LpProblem("Dream11_Team_Selection", LpMaximize)
        
        # Decision variables
        player_vars = {}
        for i, player in players_df.iterrows():
            player_vars[i] = LpVariable(f"player_{i}", cat='Binary')
        
        # Objective function: Maximize predicted points
        prob += lpSum([predicted_points[i] * player_vars[i] for i in players_df.index])
        
        # Constraints
        
        # Total players constraint
        prob += lpSum([player_vars[i] for i in players_df.index]) == self.constraints['total_players']
        
        # Budget constraint
        prob += lpSum([players_df.loc[i, 'credit_value'] * player_vars[i] 
                      for i in players_df.index]) <= self.constraints['max_budget']
        
        # Role constraints
        wicket_keepers = players_df[players_df['role'] == 'Wicket-keeper'].index
        batsmen = players_df[players_df['role'] == 'Batsman'].index
        all_rounders = players_df[players_df['role'] == 'All-rounder'].index
        bowlers = players_df[players_df['role'] == 'Bowler'].index
        
        # Wicket-keeper constraints
        wk_constraints = self.constraints['player_categories']['Wicket-keeper']
        prob += lpSum([player_vars[i] for i in wicket_keepers]) >= wk_constraints['min']
        prob += lpSum([player_vars[i] for i in wicket_keepers]) <= wk_constraints['max']
        
        # Batsman constraints
        bat_constraints = self.constraints['player_categories']['Batsman']
        prob += lpSum([player_vars[i] for i in batsmen]) >= bat_constraints['min']
        prob += lpSum([player_vars[i] for i in batsmen]) <= bat_constraints['max']
        
        # All-rounder constraints
        ar_constraints = self.constraints['player_categories']['All-rounder']
        prob += lpSum([player_vars[i] for i in all_rounders]) >= ar_constraints['min']
        prob += lpSum([player_vars[i] for i in all_rounders]) <= ar_constraints['max']
        
        # Bowler constraints
        bowl_constraints = self.constraints['player_categories']['Bowler']
        prob += lpSum([player_vars[i] for i in bowlers]) >= bowl_constraints['min']
        prob += lpSum([player_vars[i] for i in bowlers]) <= bowl_constraints['max']
        
        # Team constraints
        teams = players_df['team'].unique()
        for team in teams:
            team_players = players_df[players_df['team'] == team].index
            prob += lpSum([player_vars[i] for i in team_players]) <= self.constraints['max_from_one_team']
        
        # Solve the problem
        prob.solve()
        
        # Extract solution
        selected_players = []
        total_cost = 0
        total_predicted_points = 0
        
        if LpStatus[prob.status] == 'Optimal':
            for i in players_df.index:
                if player_vars[i].value() == 1:
                    player_info = players_df.loc[i].to_dict()
                    player_info['predicted_points'] = predicted_points[i]
                    selected_players.append(player_info)
                    total_cost += players_df.loc[i, 'credit_value']
                    total_predicted_points += predicted_points[i]
        
        return {
            'selected_players': selected_players,
            'total_cost': total_cost,
            'total_predicted_points': total_predicted_points,
            'status': LpStatus[prob.status]
        }
    
    def optimize_team_greedy(self, players_df, predicted_points):
        """
        Greedy approach for team selection
        """
        # Calculate value for money ratio
        players_df = players_df.copy()
        players_df['predicted_points'] = predicted_points
        players_df['value_ratio'] = players_df['predicted_points'] / players_df['credit_value']
        
        # Sort by value ratio
        players_df = players_df.sort_values('value_ratio', ascending=False)
        
        selected_players = []
        total_cost = 0
        role_counts = {'Wicket-keeper': 0, 'Batsman': 0, 'All-rounder': 0, 'Bowler': 0}
        team_counts = {}
        
        # Select players greedily
        for i, player in players_df.iterrows():
            # Check constraints
            if len(selected_players) >= self.constraints['total_players']:
                break
            
            if total_cost + player['credit_value'] > self.constraints['max_budget']:
                continue
            
            role = player['role']
            team = player['team']
            
            # Check role constraints
            if role in self.constraints['player_categories']:
                max_allowed = self.constraints['player_categories'][role]['max']
            else:
                max_allowed = 8  # Default fallback
            
            if role_counts[role] >= max_allowed:
                continue
            
            # Check team constraints
            if team_counts.get(team, 0) >= self.constraints['max_from_one_team']:
                continue
            
            # Add player
            selected_players.append(player.to_dict())
            total_cost += player['credit_value']
            role_counts[role] += 1
            team_counts[team] = team_counts.get(team, 0) + 1
        
        # Fill remaining spots if needed
        remaining_players = players_df[~players_df.index.isin([p['player_id'] for p in selected_players])]
        
        while len(selected_players) < self.constraints['total_players']:
            added = False
            for i, player in remaining_players.iterrows():
                if total_cost + player['credit_value'] <= self.constraints['max_budget']:
                    role = player['role']
                    team = player['team']
                    
                    # Check role constraints using new structure
                    if role in self.constraints['player_categories']:
                        max_allowed = self.constraints['player_categories'][role]['max']
                    else:
                        max_allowed = 8  # Default fallback
                    
                    if (role_counts[role] < max_allowed and
                        team_counts.get(team, 0) < self.constraints['max_from_one_team']):
                        
                        selected_players.append(player.to_dict())
                        total_cost += player['credit_value']
                        role_counts[role] += 1
                        team_counts[team] = team_counts.get(team, 0) + 1
                        added = True
                        break
            
            if not added:
                break
        
        total_predicted_points = sum([p['predicted_points'] for p in selected_players])
        
        return {
            'selected_players': selected_players,
            'total_cost': total_cost,
            'total_predicted_points': total_predicted_points,
            'role_distribution': role_counts,
            'team_distribution': team_counts
        }
    
    def generate_multiple_teams(self, players_df, predicted_points, num_teams=3):
        """
        Generate multiple team combinations
        """
        teams = []
        
        # Generate teams with different strategies
        for i in range(num_teams):
            # Add some randomness to predicted points
            noise = np.random.normal(0, 0.1, len(predicted_points))
            adjusted_points = predicted_points + noise
            
            # Ensure no negative points
            adjusted_points = np.maximum(adjusted_points, 0)
            
            team = self.optimize_team_greedy(players_df, adjusted_points)
            if team['selected_players']:
                teams.append(team)
        
        return teams
    
    def select_captain_and_vice_captain(self, selected_players):
        """
        Select captain and vice-captain based on predicted points
        """
        # Sort by predicted points
        sorted_players = sorted(selected_players, key=lambda x: x['predicted_points'], reverse=True)
        
        captain = sorted_players[0] if sorted_players else None
        vice_captain = sorted_players[1] if len(sorted_players) > 1 else None
        
        return captain, vice_captain
    
    def validate_team(self, selected_players):
        """
        Validate if team meets all Dream11 constraints
        """
        if len(selected_players) != self.constraints['total_players']:
            return False, "Team must have exactly 11 players"
        
        # Check budget
        total_cost = sum([p['credit_value'] for p in selected_players])
        if total_cost > self.constraints['max_budget']:
            return False, f"Team exceeds budget: {total_cost} > {self.constraints['max_budget']}"
        
        # Check role constraints
        role_counts = {}
        for player in selected_players:
            role = player['role']
            role_counts[role] = role_counts.get(role, 0) + 1
        
        for role, count in role_counts.items():
            min_key = f'min_{role.lower().replace("-", "_")}s'
            max_key = f'max_{role.lower().replace("-", "_")}s'
            
            if count < self.constraints.get(min_key, 0):
                return False, f"Not enough {role}s: {count} < {self.constraints.get(min_key, 0)}"
            
            if count > self.constraints.get(max_key, 11):
                return False, f"Too many {role}s: {count} > {self.constraints.get(max_key, 11)}"
        
        # Check team constraints
        team_counts = {}
        for player in selected_players:
            team = player['team']
            team_counts[team] = team_counts.get(team, 0) + 1
        
        for team, count in team_counts.items():
            if count > self.constraints['max_from_one_team']:
                return False, f"Too many players from {team}: {count} > {self.constraints['max_from_one_team']}"
        
        return True, "Team is valid"
    
    def calculate_team_metrics(self, selected_players):
        """
        Calculate various team metrics
        """
        total_predicted_points = sum([p['predicted_points'] for p in selected_players])
        total_cost = sum([p['credit_value'] for p in selected_players])
        
        # Role distribution
        role_counts = {}
        for player in selected_players:
            role = player['role']
            role_counts[role] = role_counts.get(role, 0) + 1
        
        # Team distribution
        team_counts = {}
        for player in selected_players:
            team = player['team']
            team_counts[team] = team_counts.get(team, 0) + 1
        
        # Calculate diversity score
        diversity_score = len(team_counts) / len(selected_players)
        
        # Calculate average consistency
        avg_consistency = np.mean([p['consistency_score'] for p in selected_players])
        
        # Calculate recent form score
        avg_form = np.mean([p['recent_form'] for p in selected_players])
        
        return {
            'total_predicted_points': total_predicted_points,
            'total_cost': total_cost,
            'budget_remaining': self.constraints['max_budget'] - total_cost,
            'role_distribution': role_counts,
            'team_distribution': team_counts,
            'diversity_score': diversity_score,
            'avg_consistency': avg_consistency,
            'avg_form': avg_form,
            'cost_per_point': total_cost / total_predicted_points if total_predicted_points > 0 else 0
        }
