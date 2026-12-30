import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ID_COLUMNS = {"shipment_id", "id", "record_id"}


def build_preprocessor(df: pd.DataFrame, target: str, config: dict):
    drop_cols = [target] + [c for c in ID_COLUMNS if c in df.columns and c != target]
    X = df.drop(columns=drop_cols)
    num = X.select_dtypes(include=["number"]).columns.tolist()
    cat = X.select_dtypes(exclude=["number"]).columns.tolist()

    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy=config.get("num_impute", "median"))),
        ("sc", StandardScaler() if config.get("normalize", True) else "passthrough"),
    ])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)]), num, cat


def clean(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    if config.get("drop_duplicates", True):
        df = df.drop_duplicates()
    if config.get("drop_na_rows", False):
        df = df.dropna()
    return df
