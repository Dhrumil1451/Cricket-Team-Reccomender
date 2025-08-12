import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class CricketMLModel:
    def __init__(self):
        self.rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.is_trained = False
        
    def prepare_features(self, player_data, match_data=None):
        """
        Prepare features for ML model training/prediction
        """
        features = player_data.copy()
        
        # Encode categorical variables
        categorical_cols = ['team', 'role', 'batting_style', 'bowling_style']
        
        for col in categorical_cols:
            if col in features.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    features[col] = self.label_encoders[col].fit_transform(features[col].astype(str))
                else:
                    # Handle new categories during prediction
                    known_categories = self.label_encoders[col].classes_
                    features[col] = features[col].astype(str)
                    features[col] = features[col].apply(
                        lambda x: x if x in known_categories else 'Unknown'
                    )
                    if 'Unknown' not in known_categories:
                        # Add unknown category
                        self.label_encoders[col].classes_ = np.append(known_categories, 'Unknown')
                    features[col] = self.label_encoders[col].transform(features[col])
        
        # Select numerical features for training
        numerical_cols = [
            'recent_form', 'matches_played', 'runs_scored', 'wickets_taken',
            'catches', 'strike_rate', 'economy_rate', 'consistency_score', 'credit_value'
        ]
        
        # Add derived features
        features['runs_per_match'] = features['runs_scored'] / (features['matches_played'] + 1)
        features['wickets_per_match'] = features['wickets_taken'] / (features['matches_played'] + 1)
        features['catches_per_match'] = features['catches'] / (features['matches_played'] + 1)
        features['form_credit_ratio'] = features['recent_form'] / (features['credit_value'] + 1)
        
        # Select final features
        feature_cols = categorical_cols + numerical_cols + [
            'runs_per_match', 'wickets_per_match', 'catches_per_match', 'form_credit_ratio'
        ]
        
        # Keep only available columns
        feature_cols = [col for col in feature_cols if col in features.columns]
        self.feature_names = feature_cols
        
        return features[feature_cols]
    
    def train_model(self, player_data, target_col='avg_fantasy_points'):
        """
        Train Random Forest regression model
        """
        # Prepare features
        X = self.prepare_features(player_data)
        y = player_data[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        self.rf_model.fit(X_train_scaled, y_train)
        rf_pred = self.rf_model.predict(X_test_scaled)
        
        # Calculate metrics
        rf_mae = mean_absolute_error(y_test, rf_pred)
        rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
        rf_r2 = r2_score(y_test, rf_pred)
        
        # Cross-validation scores
        rf_cv_scores = cross_val_score(self.rf_model, X_train_scaled, y_train, cv=5)
        
        self.is_trained = True
        
        return {
            'rf_metrics': {
                'mae': rf_mae,
                'rmse': rf_rmse,
                'r2': rf_r2,
                'cv_mean': rf_cv_scores.mean(),
                'cv_std': rf_cv_scores.std()
            },
            'feature_importance': {
                'rf': dict(zip(self.feature_names, self.rf_model.feature_importances_))
            }
        }
    
    def predict(self, player_data):
        """
        Make predictions using trained Random Forest model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X = self.prepare_features(player_data)
        X_scaled = self.scaler.transform(X)
        
        return self.rf_model.predict(X_scaled)
    
    def get_feature_importance(self):
        """
        Get feature importance from trained Random Forest model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        importance = self.rf_model.feature_importances_
        return dict(zip(self.feature_names, importance))
    
    def save_model(self, filepath):
        """
        Save trained model to file
        """
        model_data = {
            'rf_model': self.rf_model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }
        joblib.dump(model_data, filepath)
    
    def load_model(self, filepath):
        """
        Load trained model from file
        """
        model_data = joblib.load(filepath)
        self.rf_model = model_data['rf_model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']
        self.is_trained = model_data['is_trained']

class MatchOutcomePredictor:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.is_trained = False
    
    def prepare_match_features(self, match_data):
        """
        Prepare features for match outcome prediction
        """
        features = match_data.copy()
        
        # Encode categorical variables
        categorical_cols = ['team1', 'team2', 'venue', 'pitch_type', 'weather', 'toss_decision']
        
        for col in categorical_cols:
            if col in features.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    features[col] = self.label_encoders[col].fit_transform(features[col].astype(str))
                else:
                    known_categories = self.label_encoders[col].classes_
                    features[col] = features[col].astype(str)
                    features[col] = features[col].apply(
                        lambda x: x if x in known_categories else 'Unknown'
                    )
                    if 'Unknown' not in known_categories:
                        self.label_encoders[col].classes_ = np.append(known_categories, 'Unknown')
                    features[col] = self.label_encoders[col].transform(features[col])
        
        # Add derived features
        features['score_difference'] = features['team1_score'] - features['team2_score']
        features['total_runs'] = features['team1_score'] + features['team2_score']
        features['powerplay_difference'] = features['powerplay_score_team1'] - features['powerplay_score_team2']
        features['death_overs_difference'] = features['death_overs_team1'] - features['death_overs_team2']
        
        return features
    
    def train_match_model(self, match_data):
        """
        Train model to predict match outcomes
        """
        X = self.prepare_match_features(match_data)
        # Create binary target (1 if team1 wins, 0 if team2 wins)
        y = (match_data['winner'] == match_data['team1']).astype(int)
        
        # Select features for training
        feature_cols = [col for col in X.columns if col not in ['winner', 'margin', 'match_id', 'date']]
        X_features = X[feature_cols]
        
        # Split and train
        X_train, X_test, y_train, y_test = train_test_split(
            X_features, y, test_size=0.2, random_state=42
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model.fit(X_train_scaled, y_train)
        
        # Calculate accuracy
        train_acc = self.model.score(X_train_scaled, y_train)
        test_acc = self.model.score(X_test_scaled, y_test)
        
        self.is_trained = True
        
        return {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'feature_importance': dict(zip(feature_cols, self.model.feature_importances_))
        }
