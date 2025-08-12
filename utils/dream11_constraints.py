import pandas as pd
import numpy as np

class Dream11Constraints:
    """
    Class to handle Dream11 team selection constraints and validation
    """
    
    def __init__(self):
        # Official Dream11 constraints as of 2025
        self.constraints = {
            'total_players': 11,
            'max_budget': 100.0,
            'player_categories': {
                'Wicket-keeper': {'min': 1, 'max': 8},
                'Batsman': {'min': 1, 'max': 8},
                'All-rounder': {'min': 1, 'max': 8},
                'Bowler': {'min': 1, 'max': 8}
            },
            'max_from_one_team': 10,  # Updated from 7 to 10 in 2025
            'min_from_each_team': 1,
            'captain_multiplier': 2.0,
            'vice_captain_multiplier': 1.5
        }
    
    def validate_team_composition(self, selected_players):
        """
        Validate if team meets all Dream11 constraints
        """
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
        
        # Check total players
        if len(selected_players) != self.constraints['total_players']:
            validation_results['is_valid'] = False
            validation_results['errors'].append(
                f"Team must have exactly {self.constraints['total_players']} players. "
                f"Current: {len(selected_players)}"
            )
        
        # Check budget constraint
        total_cost = sum(player.get('credit_value', 0) for player in selected_players)
        if total_cost > self.constraints['max_budget']:
            validation_results['is_valid'] = False
            validation_results['errors'].append(
                f"Team exceeds budget limit. Cost: {total_cost}, "
                f"Limit: {self.constraints['max_budget']}"
            )
        
        # Check player category constraints
        role_counts = {}
        for player in selected_players:
            role = player.get('role', 'Unknown')
            role_counts[role] = role_counts.get(role, 0) + 1
        
        for category, limits in self.constraints['player_categories'].items():
            count = role_counts.get(category, 0)
            
            if count < limits['min']:
                validation_results['is_valid'] = False
                validation_results['errors'].append(
                    f"Not enough {category}s. Required: {limits['min']}, "
                    f"Current: {count}"
                )
            
            if count > limits['max']:
                validation_results['is_valid'] = False
                validation_results['errors'].append(
                    f"Too many {category}s. Maximum: {limits['max']}, "
                    f"Current: {count}"
                )
        
        # Check team distribution constraints
        team_counts = {}
        for player in selected_players:
            team = player.get('team', 'Unknown')
            team_counts[team] = team_counts.get(team, 0) + 1
        
        # Check max from one team
        max_team_count = max(team_counts.values()) if team_counts else 0
        if max_team_count > self.constraints['max_from_one_team']:
            validation_results['is_valid'] = False
            validation_results['errors'].append(
                f"Too many players from one team. Maximum: {self.constraints['max_from_one_team']}, "
                f"Current: {max_team_count}"
            )
        
        # Check representation from each team (assuming only 2 teams in a match)
        unique_teams = list(team_counts.keys())
        if len(unique_teams) == 2:
            for team in unique_teams:
                if team_counts[team] < self.constraints['min_from_each_team']:
                    validation_results['is_valid'] = False
                    validation_results['errors'].append(
                        f"Not enough players from {team}. Minimum: {self.constraints['min_from_each_team']}, "
                        f"Current: {team_counts[team]}"
                    )
        
        # Add warnings for strategy considerations
        if total_cost < self.constraints['max_budget'] * 0.95:
            validation_results['warnings'].append(
                f"Budget underutilized. Used: {total_cost}, "
                f"Available: {self.constraints['max_budget']}"
            )
        
        return validation_results
    
    def get_eligible_players(self, all_players, selected_players, match_teams):
        """
        Get list of players eligible for selection based on current team composition
        """
        if not selected_players:
            # All players are eligible initially
            return all_players
        
        # Calculate current constraints
        current_cost = sum(player.get('credit_value', 0) for player in selected_players)
        remaining_budget = self.constraints['max_budget'] - current_cost
        remaining_slots = self.constraints['total_players'] - len(selected_players)
        
        # Count current role distribution
        role_counts = {}
        for player in selected_players:
            role = player.get('role', 'Unknown')
            role_counts[role] = role_counts.get(role, 0) + 1
        
        # Count current team distribution
        team_counts = {}
        for player in selected_players:
            team = player.get('team', 'Unknown')
            team_counts[team] = team_counts.get(team, 0) + 1
        
        # Filter eligible players
        eligible_players = []
        
        for _, player in all_players.iterrows():
            player_dict = player.to_dict()
            
            # Check if already selected
            if any(p.get('player_id') == player_dict.get('player_id') for p in selected_players):
                continue
            
            # Check budget constraint
            if player_dict.get('credit_value', 0) > remaining_budget:
                continue
            
            # Check role constraints
            role = player_dict.get('role', 'Unknown')
            current_role_count = role_counts.get(role, 0)
            max_role_count = self.constraints['player_categories'].get(role, {}).get('max', 11)
            
            if current_role_count >= max_role_count:
                continue
            
            # Check team constraints
            team = player_dict.get('team', 'Unknown')
            current_team_count = team_counts.get(team, 0)
            
            if current_team_count >= self.constraints['max_from_one_team']:
                continue
            
            # Check if we can still meet minimum requirements
            if self.can_complete_valid_team(selected_players + [player_dict], all_players, match_teams):
                eligible_players.append(player_dict)
        
        return pd.DataFrame(eligible_players)
    
    def can_complete_valid_team(self, current_team, all_players, match_teams):
        """
        Check if current team can be completed to form a valid Dream11 team
        """
        remaining_slots = self.constraints['total_players'] - len(current_team)
        
        if remaining_slots == 0:
            return self.validate_team_composition(current_team)['is_valid']
        
        # This is a simplified check - in practice, you'd do more comprehensive validation
        # Check if we have enough budget for minimum cost players
        current_cost = sum(player.get('credit_value', 0) for player in current_team)
        remaining_budget = self.constraints['max_budget'] - current_cost
        
        # Get minimum cost among available players
        available_players = all_players[
            ~all_players['player_id'].isin([p.get('player_id') for p in current_team])
        ]
        
        if available_players.empty:
            return False
        
        min_cost_per_player = available_players['credit_value'].min()
        
        if remaining_budget < min_cost_per_player * remaining_slots:
            return False
        
        return True
    
    def calculate_team_score(self, selected_players, captain_id=None, vice_captain_id=None):
        """
        Calculate total fantasy points for a team including captain/vice-captain bonuses
        """
        total_score = 0
        
        for player in selected_players:
            base_points = player.get('predicted_points', player.get('avg_fantasy_points', 0))
            
            if captain_id and player.get('player_id') == captain_id:
                total_score += base_points * self.constraints['captain_multiplier']
            elif vice_captain_id and player.get('player_id') == vice_captain_id:
                total_score += base_points * self.constraints['vice_captain_multiplier']
            else:
                total_score += base_points
        
        return total_score
    
    def suggest_captain_vice_captain(self, selected_players):
        """
        Suggest optimal captain and vice-captain based on predicted points
        """
        # Sort players by predicted points
        sorted_players = sorted(
            selected_players, 
            key=lambda x: x.get('predicted_points', x.get('avg_fantasy_points', 0)), 
            reverse=True
        )
        
        captain_suggestions = []
        vice_captain_suggestions = []
        
        # Top 3 players for captain consideration
        for i, player in enumerate(sorted_players[:3]):
            captain_suggestions.append({
                'player': player,
                'reason': f"Rank {i+1} in predicted points ({player.get('predicted_points', player.get('avg_fantasy_points', 0)):.1f})",
                'confidence': max(0.9 - i*0.1, 0.7)
            })
        
        # Top 5 players for vice-captain consideration (excluding captain)
        for i, player in enumerate(sorted_players[1:4]):
            vice_captain_suggestions.append({
                'player': player,
                'reason': f"Rank {i+2} in predicted points ({player.get('predicted_points', player.get('avg_fantasy_points', 0)):.1f})",
                'confidence': max(0.8 - i*0.1, 0.6)
            })
        
        return {
            'captain_suggestions': captain_suggestions,
            'vice_captain_suggestions': vice_captain_suggestions
        }
    
    def get_team_statistics(self, selected_players):
        """
        Get comprehensive team statistics
        """
        if not selected_players:
            return {}
        
        # Basic statistics
        total_cost = sum(player.get('credit_value', 0) for player in selected_players)
        total_predicted_points = sum(player.get('predicted_points', player.get('avg_fantasy_points', 0)) for player in selected_players)
        
        # Role distribution
        role_distribution = {}
        for player in selected_players:
            role = player.get('role', 'Unknown')
            role_distribution[role] = role_distribution.get(role, 0) + 1
        
        # Team distribution
        team_distribution = {}
        for player in selected_players:
            team = player.get('team', 'Unknown')
            team_distribution[team] = team_distribution.get(team, 0) + 1
        
        # Performance metrics
        avg_form = np.mean([player.get('recent_form', 50) for player in selected_players])
        avg_consistency = np.mean([player.get('consistency_score', 0.5) for player in selected_players])
        
        return {
            'total_players': len(selected_players),
            'total_cost': total_cost,
            'budget_remaining': self.constraints['max_budget'] - total_cost,
            'budget_utilization': (total_cost / self.constraints['max_budget']) * 100,
            'total_predicted_points': total_predicted_points,
            'avg_points_per_player': total_predicted_points / len(selected_players),
            'role_distribution': role_distribution,
            'team_distribution': team_distribution,
            'avg_recent_form': avg_form,
            'avg_consistency': avg_consistency,
            'cost_per_point': total_cost / total_predicted_points if total_predicted_points > 0 else 0
        }
    
    def optimize_team_balance(self, selected_players):
        """
        Suggest improvements for team balance
        """
        suggestions = []
        
        # Check role balance
        role_counts = {}
        for player in selected_players:
            role = player.get('role', 'Unknown')
            role_counts[role] = role_counts.get(role, 0) + 1
        
        # Suggest balanced distribution
        ideal_distribution = {
            'Batsman': 4,
            'Bowler': 4,
            'All-rounder': 2,
            'Wicket-keeper': 1
        }
        
        for role, ideal_count in ideal_distribution.items():
            actual_count = role_counts.get(role, 0)
            if actual_count < ideal_count:
                suggestions.append(f"Consider adding more {role}s (current: {actual_count}, ideal: {ideal_count})")
            elif actual_count > ideal_count + 1:
                suggestions.append(f"Consider reducing {role}s (current: {actual_count}, ideal: {ideal_count})")
        
        # Check team distribution
        team_counts = {}
        for player in selected_players:
            team = player.get('team', 'Unknown')
            team_counts[team] = team_counts.get(team, 0) + 1
        
        teams = list(team_counts.keys())
        if len(teams) == 2:
            team1_count = team_counts.get(teams[0], 0)
            team2_count = team_counts.get(teams[1], 0)
            
            if abs(team1_count - team2_count) > 5:
                suggestions.append("Consider more balanced team distribution")
        
        return suggestions
