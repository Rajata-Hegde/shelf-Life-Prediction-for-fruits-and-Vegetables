import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, RobustScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge, LassoCV
import joblib
import warnings
import os
import sys

# Suppress all warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.ERROR)

# Try to import GPU-accelerated libraries, fallback to CPU if not available
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
    print("✓ XGBoost available")
except ImportError:
    XGB_AVAILABLE = False
    print("✗ XGBoost not available, will use CPU-only models")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
    print("✓ LightGBM available")
except ImportError:
    LGB_AVAILABLE = False
    print("✗ LightGBM not available")

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
    print("✓ CatBoost available")
except ImportError:
    CATBOOST_AVAILABLE = False
    print("✗ CatBoost not available")

# Check GPU availability
def check_gpu_support():
    """Check if GPU support is available for XGBoost"""
    if not XGB_AVAILABLE:
        return False
        
    try:
        # Test XGBoost GPU support with minimal data
        test_model = xgb.XGBRegressor(
            tree_method='gpu_hist', 
            gpu_id=0, 
            n_estimators=1,
            verbosity=0
        )
        X_test = np.random.random((10, 5))
        y_test = np.random.random(10)
        test_model.fit(X_test, y_test)
        print("✓ GPU support available for XGBoost")
        return True
    except Exception:
        print("✗ GPU not available for XGBoost, using CPU")
        return False

GPU_AVAILABLE = check_gpu_support()

def objective(trial, X, y):
    """Optuna objective function for hyperparameter optimization"""
    try:
        estimators = []
        
        # Always include Ridge regression as baseline
        ridge_alpha = trial.suggest_float('ridge_alpha', 0.1, 10.0, log=True)
        estimators.append(('ridge', Ridge(alpha=ridge_alpha)))
        
        # Add XGBoost if available
        if XGB_AVAILABLE:
            xgb_params = {
                'n_estimators': trial.suggest_int('xgb_n_estimators', 50, 500),
                'max_depth': trial.suggest_int('xgb_max_depth', 3, 10),
                'learning_rate': trial.suggest_float('xgb_learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('xgb_subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('xgb_colsample', 0.6, 1.0),
                'gamma': trial.suggest_float('xgb_gamma', 1e-8, 1.0, log=True),
                'reg_alpha': trial.suggest_float('xgb_alpha', 1e-8, 1.0, log=True),
                'reg_lambda': trial.suggest_float('xgb_lambda', 1e-8, 1.0, log=True),
                'random_state': 42,
                'verbosity': 0
            }
            
            if GPU_AVAILABLE:
                xgb_params.update({
                    'tree_method': 'gpu_hist',
                    'gpu_id': 0
                })
            else:
                xgb_params.update({
                    'tree_method': 'hist',
                    'n_jobs': -1
                })
            
            estimators.append(('xgb', xgb.XGBRegressor(**xgb_params)))
        
        # Add LightGBM if available
        if LGB_AVAILABLE:
            lgb_params = {
                'num_leaves': trial.suggest_int('lgb_num_leaves', 10, 100),
                'max_depth': trial.suggest_int('lgb_max_depth', 3, 12),
                'learning_rate': trial.suggest_float('lgb_learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('lgb_subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('lgb_colsample', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('lgb_alpha', 1e-8, 1.0, log=True),
                'reg_lambda': trial.suggest_float('lgb_lambda', 1e-8, 1.0, log=True),
                'random_state': 42,
                'verbose': -1,
                'n_jobs': -1,
                'force_col_wise': True  # Avoid LightGBM warnings
            }
            
            estimators.append(('lgb', lgb.LGBMRegressor(**lgb_params)))
        
        # Add CatBoost if available
        if CATBOOST_AVAILABLE:
            cb_params = {
                'iterations': trial.suggest_int('cb_iterations', 50, 500),
                'depth': trial.suggest_int('cb_depth', 3, 10),
                'learning_rate': trial.suggest_float('cb_learning_rate', 0.01, 0.3, log=True),
                'l2_leaf_reg': trial.suggest_float('cb_l2', 1e-3, 1.0, log=True),
                'bootstrap_type': 'Bernoulli',
                'subsample': trial.suggest_float('cb_subsample', 0.6, 1.0),
                'random_state': 42,
                'verbose': False,
                'allow_writing_files': False
            }
            
            if GPU_AVAILABLE:
                cb_params.update({
                    'task_type': 'GPU',
                    'devices': '0'
                })
            
            estimators.append(('cb', CatBoostRegressor(**cb_params)))

        # Create stacking regressor
        final_estimator_alpha = trial.suggest_float('final_alpha', 0.1, 10.0, log=True)
        stack = StackingRegressor(
            estimators=estimators, 
            final_estimator=Ridge(alpha=final_estimator_alpha),
            cv=3,
            n_jobs=1 if GPU_AVAILABLE else -1  # Avoid conflicts with GPU models
        )
        
        # Split data for validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=True
        )
        
        # Fit and predict
        stack.fit(X_train, y_train)
        preds = stack.predict(X_val)
        mse = mean_squared_error(y_val, preds)
        
        # Return MSE (lower is better)
        return mse
        
    except Exception as e:
        print(f"Warning: Trial failed with error: {str(e)}")
        return float('inf')

class AdvancedFoodFeatureEngineer:
    """Advanced feature engineering for food shelf life prediction"""
    
    def __init__(self):
        self.poly = None
        self.fitted = False
        self.feature_columns = None
        
    def fit_transform(self, df):
        df_transformed = self._transform_features(df.copy())
        
        # Store feature columns for consistency (exclude target column)
        feature_cols = [col for col in df_transformed.columns 
                    if col not in ['Shelf_Life_Days', 'shelf_life_days', 'Shelf_Life', 'shelf_life']]
        self.feature_columns = feature_cols
        
        # Keep only feature columns for processing
        df_transformed = df_transformed[feature_cols]
        
        # Apply polynomial features on numeric columns only
        numeric_features = self._get_numeric_features(df_transformed)
        
        if len(numeric_features) >= 2:  # Need at least 2 features for interactions
            self.poly = PolynomialFeatures(
                degree=2, 
                interaction_only=True, 
                include_bias=False
            )
            
            try:
                poly_features = self.poly.fit_transform(df_transformed[numeric_features])
                poly_cols = [f"poly_{i}" for i in range(poly_features.shape[1])]
                poly_df = pd.DataFrame(
                    poly_features, 
                    columns=poly_cols, 
                    index=df_transformed.index
                )
                
                # Remove original numeric features and add polynomial features
                df_transformed = df_transformed.drop(columns=numeric_features)
                df_transformed = pd.concat([df_transformed, poly_df], axis=1)
                
            except Exception as e:
                print(f"Warning: Polynomial features failed: {e}")
        
        self.fitted = True
        return df_transformed
    
    def transform(self, df):
        """Transform new data using fitted parameters"""
        if not self.fitted:
            raise ValueError("FeatureEngineer must be fitted before transform")
        
        df_transformed = self._transform_features(df.copy())
        
        # Ensure consistent columns
        for col in self.feature_columns:
            if col not in df_transformed.columns:
                df_transformed[col] = 0  # Add missing columns with default value
        
        # Remove extra columns that weren't in training
        df_transformed = df_transformed[self.feature_columns]
        
        # Apply polynomial transformation if fitted
        if self.poly is not None:
            numeric_features = self._get_numeric_features(df_transformed)
            
            if len(numeric_features) > 0:
                try:
                    poly_features = self.poly.transform(df_transformed[numeric_features])
                    poly_cols = [f"poly_{i}" for i in range(poly_features.shape[1])]
                    poly_df = pd.DataFrame(
                        poly_features, 
                        columns=poly_cols, 
                        index=df_transformed.index
                    )
                    
                    # Remove original numeric features and add polynomial features
                    df_transformed = df_transformed.drop(columns=numeric_features)
                    df_transformed = pd.concat([df_transformed, poly_df], axis=1)
                    
                except Exception as e:
                    print(f"Warning: Polynomial transform failed: {e}")
        
        return df_transformed
    
    def _get_numeric_features(self, df):
        """Get list of numeric feature columns"""
        return [col for col in df.columns if df[col].dtype in ['int64', 'float64']]
    
    def _transform_features(self, df):
        
        df = df.copy()
        
        # Clean food item names and keep original column
        if 'Food_Item' in df.columns:
            df['Food_Item'] = df['Food_Item'].astype(str).str.strip().str.lower()
        
        # Clean storage condition and keep original column
        if 'Storage_Condition' in df.columns:
            df['Storage_Condition'] = df['Storage_Condition'].astype(str).str.strip().str.title()
        
        # Clean ripeness state and keep original column
        if 'Ripeness_State' in df.columns:
            df['Ripeness_State'] = df['Ripeness_State'].astype(str).str.strip().str.title()
        
        # Create temperature mapping as additional feature
        if 'Storage_Condition' in df.columns:
            temp_mapping = {
                'Room Temperature': 25,
                'Refrigerator': 4, 
                'Freezer': -18,
                'Pantry': 20,
                'Cold Storage': 2,
                'Fridge': 4,
                'Frozen': -18
            }
            df['Storage_Temp'] = df['Storage_Condition'].map(temp_mapping)
            df['Storage_Temp'] = df['Storage_Temp'].fillna(20)  # Default to room temp
        
        # Create ripeness mapping as additional feature
        if 'Ripeness_State' in df.columns:
            ripeness_mapping = {
                'Fresh/Raw': 1.0,
                'Fresh': 1.0,
                'Raw': 1.0,
                'Underripe': 0.8,
                'Ripe But Still Good': 1.2,
                'Ripe': 1.2,
                'Slightly Overripe': 1.5,
                'Overripe': 1.8,
                'Very Ripe': 1.4
            }
            df['Ripeness_Score'] = df['Ripeness_State'].map(ripeness_mapping)
            df['Ripeness_Score'] = df['Ripeness_Score'].fillna(1.0)  # Default to fresh
        
        # Create interaction features
        if 'Storage_Temp' in df.columns and 'Ripeness_Score' in df.columns:
            df['Temp_Ripeness_Interaction'] = df['Storage_Temp'] * df['Ripeness_Score']
        
        # Fill any remaining NaN values
        df = df.fillna(0)
        
        return df

class AdvancedShelfLifePredictor:
    """Advanced machine learning model for shelf life prediction"""
    
    def __init__(self, n_trials=50):
        self.n_trials = n_trials
        self.fe = AdvancedFoodFeatureEngineer()
        self.preprocessor = None
        self.study = None
        self.best_model = None
        self.target_column = None
    
    def _validate_data(self, df, target_col=None):
        
        if df is None or df.empty:
            raise ValueError("DataFrame cannot be None or empty")
        
        df_clean = df.copy()
        
        # Standardize column names
        column_mapping = {
            'food_item': 'Food_Item',
            'Food_item': 'Food_Item',
            'storage_condition': 'Storage_Condition',
            'Storage_condition': 'Storage_Condition',
            'ripeness_state': 'Ripeness_State',
            'Ripeness_state': 'Ripeness_State',
            'shelf_life_days': 'Shelf_Life_Days',
            'Shelf_life_days': 'Shelf_Life_Days',
            'shelf_life': 'Shelf_Life_Days',
            'Shelf_life': 'Shelf_Life_Days'
        }
        
        df_clean = df_clean.rename(columns=column_mapping)
        
        # Remove rows with missing essential data
        essential_cols = ['Food_Item', 'Storage_Condition', 'Ripeness_State']
        for col in essential_cols:
            if col in df_clean.columns:
                df_clean = df_clean.dropna(subset=[col])
        
        # Clean target column if specified
        if target_col and target_col in df_clean.columns:
            df_clean = df_clean.dropna(subset=[target_col])
            # Remove negative or zero shelf life values
            df_clean = df_clean[df_clean[target_col] > 0]
        
        return df_clean
        
    def _create_preprocessor(self, df):
        """Create preprocessing pipeline"""
        categorical_features = []
        numerical_features = []
        
        for col in df.columns:
            if df[col].dtype == 'object':
                categorical_features.append(col)
            else:
                numerical_features.append(col)
        
        transformers = []
        
        if categorical_features:
            transformers.append((
                'cat', 
                OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first'), 
                categorical_features
            ))
        
        if numerical_features:
            transformers.append((
                'num', 
                RobustScaler(), 
                numerical_features
            ))
        
        if not transformers:
            # If no features, create a dummy transformer
            from sklearn.preprocessing import StandardScaler
            transformers.append(('dummy', StandardScaler(), []))
        
        return ColumnTransformer(transformers, remainder='drop')
    
    def _optimize(self, X, y):
        """Run hyperparameter optimization"""
        print(f"Starting optimization with {self.n_trials} trials...")
        
        # Ensure we have valid data
        if X.shape[0] < 10:
            raise ValueError("Need at least 10 samples for optimization")
        
        self.study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        try:
            self.study.optimize(
                lambda trial: objective(trial, X, y), 
                n_trials=self.n_trials,
                show_progress_bar=False
            )
            print(f"✓ Optimization completed. Best score: {self.study.best_value:.4f}")
        except Exception as e:
            print(f"Warning: Optimization failed: {e}")
            # Create a minimal study with default parameters
            self.study.best_params = {
                'ridge_alpha': 1.0,
                'final_alpha': 1.0
            }
            self.study.best_value = float('inf')
        import optuna.visualization.matplotlib as optuna_viz
        plt.figure(figsize=(8, 6))
        optuna_viz.plot_optimization_history(self.study)
        plt.title("Optuna Optimization History")
        plt.savefig("plots/optimization_history.png")
        plt.close()

        
    
        
    def train(self, df, target_col='Shelf_Life_Days'):
        """Train the shelf life prediction model"""
        print("🚀 Starting training process...")
        
        # Validate and clean data
        df_clean = self._validate_data(df, target_col)
        print(f"📊 Cleaned dataset shape: {df_clean.shape}")
        
        # Store target column name
        self.target_column = target_col
        
        # Check for sufficient data
        if len(df_clean) < 10:
            raise ValueError("Need at least 10 samples for training")
        
        # Feature engineering
        print("🔧 Applying feature engineering...")
        try:
            df_engineered = self.fe.fit_transform(df_clean)
            print(f"📊 Engineered features shape: {df_engineered.shape}")
        except Exception as e:
            print(f"Warning: Feature engineering failed: {e}")
            # Use original features without engineering
            df_engineered = df_clean.drop(columns=[target_col] if target_col in df_clean.columns else [])
        
        # Prepare features and target
        X = df_engineered
        y = df_clean[target_col].values
        
        print(f"📊 Final features shape: {X.shape}")
        print(f"📊 Target shape: {y.shape}")
        
        # Create and fit preprocessor
        try:
            self.preprocessor = self._create_preprocessor(X)
            X_processed = self.preprocessor.fit_transform(X)
            print(f"📊 Processed features shape: {X_processed.shape}")
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            raise
        
        # Handle edge case of no features
        if X_processed.shape[1] == 0:
            print("Warning: No features available after preprocessing")
            X_processed = np.ones((X_processed.shape[0], 1))
        
        # Optimize hyperparameters
        try:
            self._optimize(X_processed, y)
        except Exception as e:
            print(f"Warning: Optimization failed: {e}")
        
        # Create and train best model
        print("🎯 Training final model with best parameters...")
        try:
            self.best_model = self._create_best_model()
            self.best_model.fit(X_processed, y)
        except Exception as e:
            print(f"Error training model: {e}")
            # Fallback to simple Ridge regression
            from sklearn.linear_model import Ridge
            self.best_model = Ridge(alpha=1.0)
            self.best_model.fit(X_processed, y)
            print("Using fallback Ridge regression model")
        
        # Evaluate model
        try:
            train_preds = self.best_model.predict(X_processed)
            train_r2 = r2_score(y, train_preds)
            train_rmse = np.sqrt(mean_squared_error(y, train_preds))
            train_mae = mean_absolute_error(y, train_preds)
            print(f"✅ Training R² Score: {train_r2:.4f}")
            print(f"✅ Training RMSE: {train_rmse:.4f}")
            print(f"✅ Training MAE: {train_mae:.4f}")
        except Exception as e:
            print(f"Warning: Could not evaluate model: {e}")

        self.X_train = X
        self.y_train = y

        
        return self, X, y

    def plot_performance(self, X, y, save_path="plots/"):
        import os
        os.makedirs(save_path, exist_ok=True)
        X_processed = self.preprocessor.transform(X)
        y_pred = self.best_model.predict(X_processed)
        # Actual vs Predicted
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=y, y=y_pred, alpha=0.6)
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Actual vs Predicted Values')
        plt.savefig(f"{save_path}actual_vs_predicted.png")
        plt.close()
        # Residuals
        plt.figure(figsize=(8, 6))
        residuals = y - y_pred
        sns.residplot(x=y_pred, y=residuals, lowess=True, line_kws={'color': 'red', 'lw': 2})
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residual Analysis')
        plt.savefig(f"{save_path}residual_plot.png")
        plt.close()
        # Error Distribution
        plt.figure(figsize=(8, 6))
        sns.histplot(residuals, kde=True)
        plt.xlabel('Prediction Error')
        plt.title('Error Distribution')
        plt.savefig(f"{save_path}error_distribution.png")
        plt.close()
        # Feature Importance (if available)
        if hasattr(self.best_model, 'feature_importances_'):
            plt.figure(figsize=(10, 6))
            importances = self.best_model.feature_importances_
            plt.barh(range(len(importances)), importances)
            plt.title('Feature Importances')
            plt.savefig(f"{save_path}feature_importance.png")
            plt.close()


    
    def _create_best_model(self):
        """Create the best model from optimization results"""
        if self.study is None or not hasattr(self.study, 'best_params'):
            # Return simple Ridge model as fallback
            return Ridge(alpha=1.0)
            
        p = self.study.best_params
        estimators = []
        
        # Always include Ridge
        estimators.append(('ridge', Ridge(alpha=p.get('ridge_alpha', 1.0))))
        
        # Add other models based on availability and optimized parameters
        if XGB_AVAILABLE and any(key.startswith('xgb_') for key in p.keys()):
            xgb_params = {
                'n_estimators': p.get('xgb_n_estimators', 100),
                'max_depth': p.get('xgb_max_depth', 6),
                'learning_rate': p.get('xgb_learning_rate', 0.1),
                'subsample': p.get('xgb_subsample', 1.0),
                'colsample_bytree': p.get('xgb_colsample', 1.0),
                'gamma': p.get('xgb_gamma', 0),
                'reg_alpha': p.get('xgb_alpha', 0),
                'reg_lambda': p.get('xgb_lambda', 1),
                'random_state': 42,
                'verbosity': 0
            }
            
            if GPU_AVAILABLE:
                xgb_params.update({
                    'tree_method': 'gpu_hist',
                    'gpu_id': 0
                })
            else:
                xgb_params.update({
                    'tree_method': 'hist',
                    'n_jobs': -1
                })
            
            estimators.append(('xgb', xgb.XGBRegressor(**xgb_params)))
        
        if LGB_AVAILABLE and any(key.startswith('lgb_') for key in p.keys()):
            lgb_params = {
                'num_leaves': p.get('lgb_num_leaves', 31),
                'max_depth': p.get('lgb_max_depth', -1),
                'learning_rate': p.get('lgb_learning_rate', 0.1),
                'subsample': p.get('lgb_subsample', 1.0),
                'colsample_bytree': p.get('lgb_colsample', 1.0),
                'reg_alpha': p.get('lgb_alpha', 0),
                'reg_lambda': p.get('lgb_lambda', 0),
                'random_state': 42,
                'verbose': -1,
                'n_jobs': -1,
                'force_col_wise': True
            }
            
            estimators.append(('lgb', lgb.LGBMRegressor(**lgb_params)))
        
        if CATBOOST_AVAILABLE and any(key.startswith('cb_') for key in p.keys()):
            cb_params = {
                'iterations': p.get('cb_iterations', 100),
                'depth': p.get('cb_depth', 6),
                'learning_rate': p.get('cb_learning_rate', 0.1),
                'l2_leaf_reg': p.get('cb_l2', 3),
                'bootstrap_type': 'Bernoulli',
                'subsample': p.get('cb_subsample', 1.0),
                'random_state': 42,
                'verbose': False,
                'allow_writing_files': False
            }
            
            if GPU_AVAILABLE:
                cb_params.update({
                    'task_type': 'GPU',
                    'devices': '0'
                })
            
            estimators.append(('cb', CatBoostRegressor(**cb_params)))

        # If only Ridge is available, return Ridge directly
        if len(estimators) == 1:
            return estimators[0][1]
        
        # Otherwise, create stacking regressor
        try:
            return StackingRegressor(
                estimators=estimators,
                final_estimator=Ridge(alpha=p.get('final_alpha', 1.0)),
                cv=3,
                n_jobs=1 if GPU_AVAILABLE else -1
            )
        except Exception as e:
            print(f"Warning: Could not create stacking regressor: {e}")
            return Ridge(alpha=p.get('ridge_alpha', 1.0))
    
    def predict(self, df):
        """Make predictions on new data"""
        if self.best_model is None or self.preprocessor is None:
            raise ValueError("Model must be trained before making predictions")

        if df is None or df.empty:
            raise ValueError("Input DataFrame cannot be None or empty")

        print(f"🔮 Making predictions for {len(df)} samples...")

        try:
            # Clean and validate input data (without target column)
            df_clean = self._validate_data(df)
            
            # Remove target column if present
            if self.target_column and self.target_column in df_clean.columns:
                df_clean = df_clean.drop(columns=[self.target_column])
            
            print(f"📊 Input data shape: {df_clean.shape}")
            
            # Apply feature engineering
            df_engineered = self.fe.transform(df_clean)
            print(f"📊 Engineered features shape: {df_engineered.shape}")
            
            # Apply preprocessing
            X_processed = self.preprocessor.transform(df_engineered)
            print(f"📊 Processed features shape: {X_processed.shape}")
            
            # Handle edge case of no features
            if X_processed.shape[1] == 0:
                X_processed = np.ones((X_processed.shape[0], 1))
            
            # Make predictions
            predictions = self.best_model.predict(X_processed)
            
            # Ensure predictions are positive (shelf life can't be negative)
            predictions = np.maximum(predictions, 0.1)
            
            print(f"✅ Predictions completed successfully")
            return predictions
        
        except Exception as e:
            print(f"Error making predictions: {e}")
            import traceback
            traceback.print_exc()
            # Return default predictions
            return np.ones(len(df)) * 5.0  # Default 5 days
    
    def save(self, path='advanced_shelf_life_predictor.pkl'):
        """Save the trained model"""
        try:
            model_data = {
                'preprocessor': self.preprocessor,
                'model': self.best_model,
                'feature_engineer': self.fe,
                'study': self.study,
                'target_column': self.target_column
            }
            joblib.dump(model_data, path)
            print(f"✅ Model saved to {path}")
        except Exception as e:
            print(f"Error saving model: {e}")
    
    def plot_performance(self, X, y, save_path="plots/"):
        """Generate and save performance visualization plots"""
        import os
        os.makedirs(save_path, exist_ok=True)
        # Preprocess data
        X_processed = self.preprocessor.transform(X)
        y_pred = self.best_model.predict(X_processed)
        # 1. Actual vs Predicted Plot
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=y, y=y_pred, alpha=0.6)
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Actual vs Predicted Values')
        plt.savefig(f"{save_path}actual_vs_predicted.png")
        plt.close()
        # 2. Residual Plot
        plt.figure(figsize=(8, 6))
        residuals = y - y_pred
        sns.residplot(x=y_pred, y=residuals, lowess=True, line_kws={'color': 'red', 'lw': 2})
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residual Analysis')
        plt.savefig(f"{save_path}residual_plot.png")
        plt.close()
        # 3. Error Distribution
        plt.figure(figsize=(8, 6))
        sns.histplot(residuals, kde=True)
        plt.xlabel('Prediction Error')
        plt.title('Error Distribution')
        plt.savefig(f"{save_path}error_distribution.png")
        plt.close()
        # 4. Feature Importance (for tree-based models)
        if hasattr(self.best_model, 'feature_importances_'):
            plt.figure(figsize=(10, 6))
            importances = self.best_model.feature_importances_
            # If using a pipeline or stacking, get feature names accordingly
            plt.barh(range(len(importances)), importances)
            plt.title('Feature Importances')
            plt.savefig(f"{save_path}feature_importance.png")
            plt.close()

    
    @classmethod
    def load(cls, path='advanced_shelf_life_predictor.pkl'):
        """Load a trained model"""
        try:
            model_data = joblib.load(path)
            predictor = cls()
            predictor.preprocessor = model_data['preprocessor']
            predictor.best_model = model_data['model']
            predictor.fe = model_data['feature_engineer']
            predictor.study = model_data.get('study')
            predictor.target_column = model_data.get('target_column', 'Shelf_Life_Days')
            print(f"✅ Model loaded from {path}")
            return predictor
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

def generate_sample_data(n_samples=1000):
    """Generate realistic sample data for testing"""
    np.random.seed(42)
    
    food_items = [
        'apple', 'banana', 'bread', 'milk', 'cheese', 
        'tomato', 'lettuce', 'chicken', 'fish', 'yogurt',
        'carrots', 'broccoli', 'eggs', 'butter', 'orange'
    ]
    
    storage_conditions = [
        'Room Temperature', 'Refrigerator', 'Freezer', 
        'Pantry', 'Cold Storage'
    ]
    
    ripeness_states = [
        'Fresh/Raw', 'Underripe', 'Ripe but still good', 
        'Slightly Overripe', 'Fresh', 'Ripe'
    ]
    
    data = []
    for _ in range(n_samples):
        food_item = np.random.choice(food_items)
        storage_condition = np.random.choice(storage_conditions)
        ripeness_state = np.random.choice(ripeness_states)
        
        # Generate realistic shelf life based on food type and conditions
        base_shelf_life = {
            'apple': 7, 'banana': 5, 'bread': 3, 'milk': 7, 'cheese': 14,
            'tomato': 5, 'lettuce': 7, 'chicken': 3, 'fish': 2, 'yogurt': 10,
            'carrots': 14, 'broccoli': 5, 'eggs': 21, 'butter': 30, 'orange': 10
        }.get(food_item, 7)
        
        # Modify based on storage condition
        storage_multiplier = {
            'Room Temperature': 1.0,
            'Refrigerator': 2.0,
            'Freezer': 10.0,
            'Pantry': 1.2,
            'Cold Storage': 2.5
        }.get(storage_condition, 1.0)
        
        # Modify based on ripeness
        ripeness_multiplier = {
            'Fresh/Raw': 1.0,
            'Fresh': 1.0,
            'Underripe': 1.2,
            'Ripe but still good': 0.8,
            'Ripe': 0.9,
            'Slightly Overripe': 0.5
        }.get(ripeness_state, 1.0)
        
        shelf_life = int(
            base_shelf_life * 
            storage_multiplier * 
            ripeness_multiplier * 
            np.random.uniform(0.7, 1.3)
        )
        
        shelf_life = max(1, shelf_life)  # Minimum 1 day
        
        data.append({
            'Food_Item': food_item,
            'Storage_Condition': storage_condition,
            'Ripeness_State': ripeness_state,
            'Shelf_Life_Days': shelf_life
        })
    
    return pd.DataFrame(data)

def main():
    """Main execution function"""
    print("🥗 Advanced Shelf Life Predictor")
    print("=" * 60)
    
    try:
        # Load only paper.csv
        data_file = 'paper.csv'
        if not os.path.exists(data_file):
            print(f"❌ Required dataset not found: {data_file}")
            print("Please place paper.csv in the current working directory and run again.")
            return

        print(f"📂 Loading data from {data_file}")
        try:
            df = pd.read_csv(data_file)
        except Exception as e:
            print(f"❌ Error loading {data_file}: {e}")
            return
        
        print(f"📊 Dataset shape: {df.shape}")
        print(f"📊 Columns: {list(df.columns)}")
        print("\n📋 First few rows:")
        print(df.head())
                # Check for target column
        target_cols = ['Shelf_Life_Days', 'shelf_life_days', 'Shelf_Life', 'shelf_life']
        target_col = None
        
        for col in target_cols:
            if col in df.columns:
                target_col = col
                break
        
        if target_col is None:
            print("❌ No target column found. Looking for columns containing 'shelf' or 'life'...")
            potential_targets = [col for col in df.columns if 'shelf' in col.lower() or 'life' in col.lower()]
            if potential_targets:
                target_col = potential_targets[0]
                print(f"📊 Using '{target_col}' as target column")
            else:
                print("❌ No suitable target column found. Please check your data.")
                return
        
        print(f"🎯 Target column: {target_col}")
        
        # Basic data validation
        print(f"📊 Target statistics:")
        print(df[target_col].describe())
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"\n⚠️  Missing values found:")
            print(missing_counts[missing_counts > 0])
        
        # Initialize and train model
        print("\n🚀 Initializing Advanced Shelf Life Predictor...")
        predictor = AdvancedShelfLifePredictor(n_trials=50)
        
        # Train the model
        print("\n🎓 Training model...")
        predictor, X, y = predictor.train(df)
        predictor.plot_performance(X, y)

        
        # Test predictions on training data
        print("\n🔮 Testing predictions...")
        try:
            sample_data = df.head(10).copy()
            predictions = predictor.predict(sample_data)
            
            print("Sample predictions:")
            print("-" * 50)
            for i, (idx, row) in enumerate(sample_data.iterrows()):
                actual = df.loc[idx, target_col] if target_col in df.columns else "N/A"
                pred = predictions[i]
                print(f"Item {i+1}: {row.get('Food_Item', 'Unknown')} -> "
                      f"Predicted: {pred:.1f} days, Actual: {actual}")
        except Exception as e:
            print(f"Error making test predictions: {e}")
        
        # Save the model
        print("\n💾 Saving model...")
        predictor.save('advanced_shelf_life_predictor.pkl')
        
        # Demonstrate loading the model
        print("\n🔄 Testing model loading...")
        try:
            loaded_predictor = AdvancedShelfLifePredictor.load('advanced_shelf_life_predictor.pkl')
            print("✅ Model loaded successfully!")
            
            # Test prediction with loaded model
            test_predictions = loaded_predictor.predict(df.head(3))
            print(f"✅ Test predictions from loaded model: {test_predictions}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
        
        print("\n🎉 Training completed successfully!")
        print("=" * 60)
        print("Usage examples:")
        print("1. predictor = AdvancedShelfLifePredictor()")
        print("2. predictor.train(your_dataframe, 'target_column')")
        print("3. predictions = predictor.predict(new_data)")
        print("4. predictor.save('model.pkl')")
        print("5. loaded_model = AdvancedShelfLifePredictor.load('model.pkl')")
        
    except Exception as e:
        print(f"❌ Error in main execution: {e}")
        import traceback
        traceback.print_exc()

def demo_usage():
    """Demonstrate model usage with custom data"""
    print("\n🎮 Demo Mode - Creating custom prediction example")
    print("=" * 60)
    
    # Create sample prediction data
    new_food_items = pd.DataFrame({
        'Food_Item': ['apple', 'milk', 'bread', 'chicken'],
        'Storage_Condition': ['Refrigerator', 'Refrigerator', 'Room Temperature', 'Freezer'],
        'Ripeness_State': ['Fresh', 'Fresh/Raw', 'Fresh', 'Fresh/Raw']
    })
    
    print("Sample food items for prediction:")
    print(new_food_items)
    
    try:
        # Try to load existing model
        if os.path.exists('advanced_shelf_life_predictor.pkl'):
            predictor = AdvancedShelfLifePredictor.load('advanced_shelf_life_predictor.pkl')
            predictions = predictor.predict(new_food_items)
            
            print("\n🔮 Shelf Life Predictions:")
            print("-" * 40)
            for i, (_, row) in enumerate(new_food_items.iterrows()):
                print(f"{row['Food_Item'].title()} ({row['Storage_Condition']}, {row['Ripeness_State']}): "
                      f"{predictions[i]:.1f} days")
        else:
            print("❌ No trained model found. Please run main() first to train a model.")
            
    except Exception as e:
        print(f"Error in demo: {e}")

def interactive_prediction():
    """Interactive prediction interface"""
    print("\n🎯 Interactive Shelf Life Predictor")
    print("=" * 50)
    
    try:
        if not os.path.exists('advanced_shelf_life_predictor.pkl'):
            print("❌ No trained model found. Please run main() first.")
            return
        
        predictor = AdvancedShelfLifePredictor.load('advanced_shelf_life_predictor.pkl')
        
        while True:
            print("\nEnter food item details (or 'quit' to exit):")
            
            food_item = input("Food item: ").strip()
            if food_item.lower() == 'quit':
                break
            
            print("Storage conditions: Room Temperature, Refrigerator, Freezer, Pantry, Cold Storage")
            storage = input("Storage condition: ").strip()
            
            print("Ripeness states: Fresh/Raw, Fresh, Underripe, Ripe, Slightly Overripe")
            ripeness = input("Ripeness state: ").strip()
            
            # Create prediction data
            pred_data = pd.DataFrame({
                'Food_Item': [food_item],
                'Storage_Condition': [storage],
                'Ripeness_State': [ripeness]
            })
            
            try:
                prediction = predictor.predict(pred_data)[0]
                print(f"\n🔮 Predicted shelf life: {prediction:.1f} days")
                
                # Provide storage tips
                if prediction < 3:
                    print("⚠️  This item should be consumed soon!")
                elif prediction < 7:
                    print("📅 This item should be good for about a week")
                else:
                    print("✅ This item has good longevity")
                    
            except Exception as e:
                print(f"Error making prediction: {e}")
    
    except Exception as e:
        print(f"Error in interactive mode: {e}")

if __name__ == "__main__":
    print("🥗 Advanced Food Shelf Life Predictor")
    print("Powered by Machine Learning & Hyperparameter Optimization")
    print("=" * 60)
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == 'demo':
            demo_usage()
        elif sys.argv[1] == 'interactive':
            interactive_prediction()
        elif sys.argv[1] == 'main':
            main()
        else:
            print("Available commands: main, demo, interactive")
    else:
        # Run main by default
        main()
        
        # Ask user what they want to do next
        print("\nWhat would you like to do next?")
        print("1. Run demo with sample predictions")
        print("2. Enter interactive prediction mode")
        print("3. Exit")
        
        try:
            choice = input("\nEnter choice (1-3): ").strip()
            if choice == '1':
                demo_usage()
            elif choice == '2':
                interactive_prediction()
            elif choice == '3':
                print("👋 Goodbye!")
            else:
                print("Invalid choice. Exiting...")
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
        except Exception:
            print("Exiting...")
                