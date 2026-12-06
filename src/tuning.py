"""Models and Optuna tuning. Same budget and seed for both XGBoost models."""
import numpy as np
import optuna
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42


def make_ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))


def make_xgb(params):
    return xgb.XGBRegressor(objective="reg:absoluteerror", tree_method="hist", random_state=SEED,
                            n_jobs=-1, **params)


def tune_xgb(X_tr, y_tr, X_val, y_val, n_trials=20):
    """Minimise validation MAE. X_val must come AFTER X_tr in time (with a gap)."""
    def objective(trial):
        p = dict(n_estimators=trial.suggest_int("n_estimators", 100, 400, step=50),
                 learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                 max_depth=trial.suggest_int("max_depth", 3, 8),
                 min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
                 subsample=trial.suggest_float("subsample", 0.6, 1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                 reg_lambda=trial.suggest_float("reg_lambda", 0.1, 20.0, log=True))
        m = make_xgb(p).fit(X_tr, y_tr)
        return float(np.mean(np.abs(m.predict(X_val) - y_val)))
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params