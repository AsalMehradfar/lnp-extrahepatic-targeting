import os
import random
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

SEED = 42

random.seed(SEED)
rng = np.random.default_rng(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)


def train_logistic_regression(X_train, y_train):
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.5,
            C=1.0,
            max_iter=10000,
            class_weight="balanced",
            random_state=SEED
        ))
    ])
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train):
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("clf", RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED
        ))
    ])
    model.fit(X_train, y_train)
    return model

def train_xgboost(X_train, y_train):
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("clf", XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=SEED, 
            seed=SEED
        ))
    ])
    model.fit(X_train, y_train)
    return model