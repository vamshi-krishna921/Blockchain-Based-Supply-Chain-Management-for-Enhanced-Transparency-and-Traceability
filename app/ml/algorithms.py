from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

ALGORITHMS = {
    "logistic": lambda p: LogisticRegression(max_iter=1000, **p),
    "decision_tree": lambda p: DecisionTreeClassifier(random_state=42, **p),
    "random_forest": lambda p: RandomForestClassifier(random_state=42, **p),
    "gradient_boosting": lambda p: GradientBoostingClassifier(random_state=42, **p),
    "svm": lambda p: SVC(probability=True, random_state=42, **p),
    "xgboost": lambda p: XGBClassifier(eval_metric="mlogloss", random_state=42, verbosity=0, **p),
    "lightgbm": lambda p: LGBMClassifier(random_state=42, verbose=-1, **p),
}

PARAM_GRIDS = {
    "random_forest": {"n_estimators": [100, 200], "max_depth": [None, 10]},
    "xgboost": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
    "logistic": {"C": [0.1, 1.0, 10.0]},
    "lightgbm": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
}
