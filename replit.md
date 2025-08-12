# Cricket Fantasy Team Recommender

## Overview

This is a Cricket Fantasy Team Recommender application built with Streamlit that helps users optimize their Dream11 fantasy cricket teams using machine learning and optimization techniques. The application provides player analytics, team recommendations, model evaluation, and performance dashboards to assist fantasy cricket enthusiasts in making data-driven decisions.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web application with multi-page architecture
- **UI Components**: Custom CSS styling with cricket-themed design
- **Visualization**: Plotly for interactive charts and graphs
- **Navigation**: Multi-page structure with sidebar navigation

### Backend Architecture
- **Core Engine**: Python-based ML pipeline with modular components
- **ML Models**: Ensemble approach using Random Forest and XGBoost regressors
- **Optimization**: Linear Programming using PuLP for team selection optimization
- **Feature Engineering**: Custom feature engineering pipeline for cricket statistics

### Data Processing Pipeline
- **Data Loading**: Modular data loader supporting both sample and external data sources
- **Feature Engineering**: Advanced cricket-specific feature extraction and transformation
- **Model Training**: Automated ML pipeline with cross-validation and performance metrics
- **Prediction**: Real-time player performance prediction and team optimization

## Key Components

### 1. ML Models (`models/ml_models.py`)
- **Random Forest Regressor**: Primary model for player performance prediction
- **XGBoost Regressor**: Alternative model for comparison and ensemble
- **Feature Preprocessing**: StandardScaler and LabelEncoder for data normalization
- **Model Evaluation**: Comprehensive metrics including MAE, MSE, and R² score

### 2. Team Optimizer (`models/team_optimizer.py`)
- **Linear Programming**: Uses PuLP library for constraint-based optimization
- **Dream11 Constraints**: Enforces all official Dream11 rules and limitations
- **Budget Optimization**: Maximizes predicted points within budget constraints
- **Role Balance**: Ensures proper distribution of wicket-keepers, batsmen, all-rounders, and bowlers

### 3. Feature Engineering (`models/feature_engineering.py`)
- **Recent Form Calculation**: Analyzes last N matches performance
- **Matchup Factors**: Considers opponent strength and venue conditions
- **Player Statistics**: Comprehensive cricket statistics processing
- **Consistency Scoring**: Evaluates player performance reliability

### 4. User Interface Pages
- **Team Recommender**: Main optimization interface
- **Model Evaluation**: Performance analysis and model comparison
- **Player Analytics**: Individual player insights and statistics
- **Performance Dashboard**: Historical analysis and trends

### 5. Utility Components
- **Data Loader**: Handles sample data generation and external data integration
- **Dream11 Constraints**: Validates team composition against official rules
- **Explainability Engine**: Provides interpretable AI explanations using SHAP

## Data Flow

1. **Data Ingestion**: Load player statistics and match data
2. **Feature Engineering**: Transform raw data into ML-ready features
3. **Model Training**: Train ensemble models on historical performance
4. **Prediction**: Generate performance predictions for upcoming matches
5. **Optimization**: Apply linear programming to select optimal team
6. **Validation**: Ensure team meets all Dream11 constraints
7. **Presentation**: Display recommendations with explanations

## External Dependencies

### Core Libraries
- **Streamlit**: Web application framework
- **Pandas/NumPy**: Data manipulation and numerical computing
- **Plotly**: Interactive visualization
- **Scikit-learn**: Machine learning algorithms and preprocessing
- **XGBoost**: Advanced gradient boosting
- **PuLP**: Linear programming optimization
- **SHAP**: Model explainability

### Data Sources
- **Cricket API**: External cricket data (configurable with API key)
- **Sample Data**: Built-in sample dataset for demonstration
- **Cricsheet**: Historical cricket match data (planned integration)

## Deployment Strategy

### Development Environment
- **Framework**: Streamlit for rapid prototyping and deployment
- **Dependencies**: Requirements managed through standard Python package management
- **Configuration**: Environment variables for API keys and settings

### Production Considerations
- **Scalability**: Modular architecture supports horizontal scaling
- **Data Storage**: Currently file-based, designed for easy database integration
- **API Integration**: Extensible data loader for real-time cricket data
- **Performance**: Caching mechanisms for improved response times

## User Preferences

Preferred communication style: Simple, everyday language.

## Changelog

Changelog:
- July 04, 2025. Initial setup