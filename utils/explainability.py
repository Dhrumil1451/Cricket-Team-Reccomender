import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
# SHAP integration - fallback if not available
SHAP_AVAILABLE = False
shap = None
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    pass
import warnings
warnings.filterwarnings('ignore')

class ExplainabilityEngine:
    """
    Explainable AI engine for cricket fantasy team recommendations
    """
    
    def __init__(self, model, feature_names):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self.feature_importance = {}
        
    def initialize_explainer(self, X_train):
        """
        Initialize SHAP explainer for model interpretability
        """
        try:
            if SHAP_AVAILABLE and shap is not None:
                # For tree-based models
                if hasattr(self.model, 'feature_importances_'):
                    self.explainer = shap.TreeExplainer(self.model)
                else:
                    # For other models
                    self.explainer = shap.KernelExplainer(self.model.predict, X_train.sample(100))
            
            # Calculate global feature importance
            if hasattr(self.model, 'feature_importances_'):
                self.feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
            
        except Exception as e:
            print(f"Error initializing explainer: {e}")
            # Fallback to simple feature importance
            if hasattr(self.model, 'feature_importances_'):
                self.feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
    
    def explain_player_prediction(self, player_data, prediction_value):
        """
        Explain why a specific player was predicted to score certain fantasy points
        """
        explanations = []
        
        # Get feature values for this player
        player_features = {}
        for feature in self.feature_names:
            if feature in player_data:
                player_features[feature] = player_data[feature]
        
        # Generate explanations based on feature importance and values
        sorted_features = sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)
        
        for feature, importance in sorted_features[:5]:  # Top 5 features
            if feature in player_features:
                value = player_features[feature]
                
                # Generate context-specific explanations
                explanation = self.generate_feature_explanation(feature, value, importance, player_data)
                explanations.append(explanation)
        
        return {
            'prediction': prediction_value,
            'explanations': explanations,
            'confidence': self.calculate_prediction_confidence(player_data),
            'key_factors': self.identify_key_factors(player_data)
        }
    
    def generate_feature_explanation(self, feature, value, importance, player_data):
        """
        Generate human-readable explanation for a feature
        """
        player_name = player_data.get('player_name', 'Player')
        role = player_data.get('role', 'Player')
        
        # Feature-specific explanations
        if feature == 'recent_form':
            if value > 80:
                impact = "very positive"
                reason = f"excellent recent form ({value:.1f}/100)"
            elif value > 70:
                impact = "positive"
                reason = f"good recent form ({value:.1f}/100)"
            elif value > 50:
                impact = "neutral"
                reason = f"average recent form ({value:.1f}/100)"
            else:
                impact = "negative"
                reason = f"poor recent form ({value:.1f}/100)"
        
        elif feature == 'consistency_score':
            if value > 0.8:
                impact = "very positive"
                reason = f"highly consistent performer ({value:.2f})"
            elif value > 0.7:
                impact = "positive"
                reason = f"consistent performer ({value:.2f})"
            else:
                impact = "neutral"
                reason = f"moderate consistency ({value:.2f})"
        
        elif feature == 'strike_rate':
            if role in ['Batsman', 'Wicket-keeper', 'All-rounder']:
                if value > 140:
                    impact = "very positive"
                    reason = f"excellent strike rate ({value:.1f})"
                elif value > 120:
                    impact = "positive"
                    reason = f"good strike rate ({value:.1f})"
                else:
                    impact = "neutral"
                    reason = f"average strike rate ({value:.1f})"
            else:
                impact = "neutral"
                reason = f"strike rate not critical for {role}"
        
        elif feature == 'economy_rate':
            if role in ['Bowler', 'All-rounder']:
                if value < 7:
                    impact = "very positive"
                    reason = f"excellent economy rate ({value:.1f})"
                elif value < 8:
                    impact = "positive"
                    reason = f"good economy rate ({value:.1f})"
                else:
                    impact = "negative"
                    reason = f"high economy rate ({value:.1f})"
            else:
                impact = "neutral"
                reason = f"economy rate not applicable for {role}"
        
        elif feature == 'avg_fantasy_points':
            if value > 45:
                impact = "very positive"
                reason = f"high average fantasy points ({value:.1f})"
            elif value > 35:
                impact = "positive"
                reason = f"good average fantasy points ({value:.1f})"
            else:
                impact = "neutral"
                reason = f"moderate average fantasy points ({value:.1f})"
        
        elif feature == 'credit_value':
            if value < 8.5:
                impact = "positive"
                reason = f"budget-friendly option ({value:.1f} credits)"
            elif value > 9.5:
                impact = "neutral"
                reason = f"premium player ({value:.1f} credits)"
            else:
                impact = "neutral"
                reason = f"fair value ({value:.1f} credits)"
        
        else:
            # Generic explanation
            impact = "neutral"
            reason = f"{feature}: {value}"
        
        return {
            'feature': feature,
            'value': value,
            'importance': importance,
            'impact': impact,
            'reason': reason,
            'contribution': importance * 100
        }
    
    def calculate_prediction_confidence(self, player_data):
        """
        Calculate confidence score for the prediction
        """
        confidence_factors = []
        
        # Recent form factor
        recent_form = player_data.get('recent_form', 50)
        if recent_form > 80:
            confidence_factors.append(0.9)
        elif recent_form > 60:
            confidence_factors.append(0.75)
        else:
            confidence_factors.append(0.6)
        
        # Consistency factor
        consistency = player_data.get('consistency_score', 0.5)
        confidence_factors.append(consistency)
        
        # Matches played factor
        matches_played = player_data.get('matches_played', 0)
        if matches_played > 10:
            confidence_factors.append(0.9)
        elif matches_played > 5:
            confidence_factors.append(0.75)
        else:
            confidence_factors.append(0.6)
        
        # Average confidence
        confidence = np.mean(confidence_factors)
        
        return {
            'score': confidence,
            'level': 'High' if confidence > 0.8 else 'Medium' if confidence > 0.6 else 'Low',
            'factors': confidence_factors
        }
    
    def identify_key_factors(self, player_data):
        """
        Identify the key factors influencing the prediction
        """
        key_factors = []
        
        role = player_data.get('role', 'Player')
        recent_form = player_data.get('recent_form', 50)
        consistency = player_data.get('consistency_score', 0.5)
        
        # Role-specific factors
        if role == 'Batsman':
            key_factors.extend([
                'Strike rate and scoring ability',
                'Recent batting form',
                'Consistency in scoring runs'
            ])
        elif role == 'Bowler':
            key_factors.extend([
                'Wicket-taking ability',
                'Economy rate control',
                'Recent bowling form'
            ])
        elif role == 'All-rounder':
            key_factors.extend([
                'Balance between batting and bowling',
                'Versatility in different conditions',
                'Overall contribution potential'
            ])
        else:  # Wicket-keeper
            key_factors.extend([
                'Batting performance',
                'Keeping skills and dismissals',
                'Additional responsibility bonus'
            ])
        
        # Form-based factors
        if recent_form > 80:
            key_factors.append('Currently in excellent form')
        elif recent_form < 50:
            key_factors.append('Recent form concerns')
        
        # Consistency factors
        if consistency > 0.8:
            key_factors.append('Highly reliable performer')
        elif consistency < 0.6:
            key_factors.append('Inconsistent performances')
        
        return key_factors
    
    def create_feature_importance_chart(self):
        """
        Create interactive feature importance visualization
        """
        if not self.feature_importance:
            return None
        
        # Sort features by importance
        sorted_features = sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)
        features, importance = zip(*sorted_features[:10])  # Top 10 features
        
        fig = go.Figure([
            go.Bar(
                x=list(importance),
                y=list(features),
                orientation='h',
                marker_color='lightblue',
                text=[f'{imp:.3f}' for imp in importance],
                textposition='auto'
            )
        ])
        
        fig.update_layout(
            title='Feature Importance for Fantasy Point Prediction',
            xaxis_title='Importance Score',
            yaxis_title='Features',
            height=400,
            yaxis={'categoryorder': 'total ascending'}
        )
        
        return fig
    
    def explain_team_selection(self, selected_players, all_players):
        """
        Explain why specific players were selected for the team
        """
        team_explanations = []
        
        # Sort selected players by predicted points
        sorted_players = sorted(
            selected_players, 
            key=lambda x: x.get('predicted_points', x.get('avg_fantasy_points', 0)), 
            reverse=True
        )
        
        for i, player in enumerate(sorted_players):
            explanation = {
                'player': player,
                'rank': i + 1,
                'selection_reasons': [],
                'comparison_stats': {}
            }
            
            # Generate selection reasons
            predicted_points = player.get('predicted_points', player.get('avg_fantasy_points', 0))
            
            # Compare with other players of same role
            same_role_players = [p for p in all_players if p.get('role') == player.get('role')]
            if same_role_players:
                role_avg = np.mean([p.get('predicted_points', p.get('avg_fantasy_points', 0)) for p in same_role_players])
                
                if predicted_points > role_avg * 1.2:
                    explanation['selection_reasons'].append(f"Significantly above average for {player.get('role', 'role')}s")
                elif predicted_points > role_avg:
                    explanation['selection_reasons'].append(f"Above average performer for {player.get('role', 'role')}s")
            
            # Value for money
            credit_value = player.get('credit_value', 8)
            value_ratio = predicted_points / credit_value
            
            if value_ratio > 5:
                explanation['selection_reasons'].append("Excellent value for money")
            elif value_ratio > 4:
                explanation['selection_reasons'].append("Good value for money")
            
            # Recent form
            recent_form = player.get('recent_form', 50)
            if recent_form > 80:
                explanation['selection_reasons'].append("Excellent recent form")
            elif recent_form > 70:
                explanation['selection_reasons'].append("Good recent form")
            
            # Consistency
            consistency = player.get('consistency_score', 0.5)
            if consistency > 0.8:
                explanation['selection_reasons'].append("Highly consistent performer")
            
            team_explanations.append(explanation)
        
        return team_explanations
    
    def create_player_comparison_chart(self, selected_players, alternative_players):
        """
        Create visualization comparing selected vs alternative players
        """
        # Prepare data for comparison
        selected_data = []
        alternative_data = []
        
        for player in selected_players:
            selected_data.append({
                'name': player.get('player_name', 'Unknown'),
                'predicted_points': player.get('predicted_points', player.get('avg_fantasy_points', 0)),
                'credit_value': player.get('credit_value', 8),
                'recent_form': player.get('recent_form', 50),
                'type': 'Selected'
            })
        
        for player in alternative_players[:5]:  # Top 5 alternatives
            alternative_data.append({
                'name': player.get('player_name', 'Unknown'),
                'predicted_points': player.get('predicted_points', player.get('avg_fantasy_points', 0)),
                'credit_value': player.get('credit_value', 8),
                'recent_form': player.get('recent_form', 50),
                'type': 'Alternative'
            })
        
        # Combine data
        all_data = selected_data + alternative_data
        df = pd.DataFrame(all_data)
        
        # Create scatter plot
        fig = px.scatter(
            df, 
            x='credit_value', 
            y='predicted_points',
            color='type',
            size='recent_form',
            hover_name='name',
            title='Selected vs Alternative Players Comparison'
        )
        
        return fig
    
    def generate_team_report(self, selected_players, team_stats, explanations):
        """
        Generate comprehensive team analysis report
        """
        report = {
            'team_overview': {
                'total_players': len(selected_players),
                'total_cost': team_stats.get('total_cost', 0),
                'predicted_points': team_stats.get('total_predicted_points', 0),
                'budget_utilization': team_stats.get('budget_utilization', 0)
            },
            'strengths': [],
            'weaknesses': [],
            'recommendations': [],
            'risk_factors': []
        }
        
        # Analyze team strengths
        avg_form = team_stats.get('avg_recent_form', 50)
        if avg_form > 75:
            report['strengths'].append(f"Team has excellent recent form (avg: {avg_form:.1f})")
        
        avg_consistency = team_stats.get('avg_consistency', 0.5)
        if avg_consistency > 0.75:
            report['strengths'].append(f"Team has high consistency (avg: {avg_consistency:.2f})")
        
        # Analyze balance
        role_dist = team_stats.get('role_distribution', {})
        if len(role_dist) == 4:  # All roles represented
            report['strengths'].append("Well-balanced team composition across all roles")
        
        # Identify weaknesses
        budget_util = team_stats.get('budget_utilization', 0)
        if budget_util < 90:
            report['weaknesses'].append(f"Budget underutilized ({budget_util:.1f}%)")
        
        # Risk factors
        team_dist = team_stats.get('team_distribution', {})
        if team_dist:
            max_from_team = max(team_dist.values())
            if max_from_team > 7:
                report['risk_factors'].append(f"High dependency on one team ({max_from_team} players)")
        
        # Recommendations
        if budget_util < 95:
            report['recommendations'].append("Consider upgrading players to utilize full budget")
        
        if avg_form < 60:
            report['recommendations'].append("Consider players with better recent form")
        
        return report
