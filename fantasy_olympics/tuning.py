"""
Hyperparameter tuning for Winter Olympics fantasy draft models.

Supports:
- Time-series cross-validation (expanding window respecting Olympics order)
- Grid search and random search via sklearn
- Bayesian optimization via Optuna (if installed)

Usage:
    python -m fantasy_olympics.cli tune --model placement
    python -m fantasy_olympics.cli tune --model points --method optuna --trials 50
"""

import json
import os
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import ParameterGrid, ParameterSampler

# Try to import optuna for Bayesian optimization
try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False


# Default hyperparameter search space for XGBoost
DEFAULT_PARAM_SPACE = {
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "n_estimators": [50, 100, 150, 200],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5],
    "reg_alpha": [0, 0.1, 1.0],
    "reg_lambda": [1.0, 2.0, 5.0],
}

# Optuna search space (continuous ranges for better exploration)
OPTUNA_PARAM_SPACE = {
    "max_depth": (2, 8),  # int
    "learning_rate": (0.01, 0.3),  # log scale
    "n_estimators": (50, 300),  # int
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.5, 1.0),
    "min_child_weight": (1, 10),  # int
    "reg_alpha": (1e-8, 10.0),  # log scale
    "reg_lambda": (1e-8, 10.0),  # log scale
}


class TimeSeriesOlympicsSplit:
    """
    Time-series cross-validation split for Olympics data.

    Uses expanding window: train on years 1...N, test on year N+1.
    Each split uses all previous Olympics for training.
    """

    def __init__(self, min_train_years: int = 2):
        """
        Args:
            min_train_years: Minimum Olympics needed for training
        """
        self.min_train_years = min_train_years

    def split(self, X: pd.DataFrame, y=None, groups=None) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test splits respecting temporal order.

        Args:
            X: DataFrame with 'year' column
            y: Ignored
            groups: Ignored

        Yields:
            Tuple of (train_indices, test_indices)
        """
        if "year" not in X.columns:
            raise ValueError("X must have 'year' column for time series split")

        years = sorted(X["year"].unique())
        splits = []

        for i in range(self.min_train_years, len(years)):
            train_years = years[:i]
            test_year = years[i]

            train_idx = X[X["year"].isin(train_years)].index.values
            test_idx = X[X["year"] == test_year].index.values

            if len(train_idx) > 0 and len(test_idx) > 0:
                splits.append((train_idx, test_idx))

        return splits

    def get_n_splits(self, X: pd.DataFrame = None, y=None, groups=None) -> int:
        """Return number of splits."""
        if X is None:
            return 0
        years = X["year"].unique()
        return max(0, len(years) - self.min_train_years)


def evaluate_xgb_params(
    X: pd.DataFrame,
    y: pd.Series,
    params: Dict,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    metric: str = "rmse"
) -> Dict[str, float]:
    """
    Evaluate XGBoost parameters using cross-validation.

    Args:
        X: Feature matrix (without year column)
        y: Target values
        params: XGBoost parameters to evaluate
        cv_splits: Pre-computed train/test splits
        metric: Evaluation metric ("rmse", "mae")

    Returns:
        Dict with mean and std of metric across folds
    """
    scores = []

    for train_idx, test_idx in cv_splits:
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Remove year column if present
        feature_cols = [c for c in X_train.columns if c != "year"]
        X_train_features = X_train[feature_cols]
        X_test_features = X_test[feature_cols]

        # Train model
        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            **params
        )
        model.fit(X_train_features, y_train, verbose=False)

        # Predict and score
        pred = model.predict(X_test_features)

        if metric == "rmse":
            score = np.sqrt(np.mean((y_test - pred) ** 2))
        elif metric == "mae":
            score = np.mean(np.abs(y_test - pred))
        else:
            raise ValueError(f"Unknown metric: {metric}")

        scores.append(score)

    return {
        "mean": np.mean(scores),
        "std": np.std(scores),
        "scores": scores,
    }


def tune_random_search(
    X: pd.DataFrame,
    y: pd.Series,
    param_space: Dict = None,
    n_iter: int = 50,
    min_train_years: int = 2,
    metric: str = "rmse",
    random_state: int = 42,
    verbose: bool = True
) -> Tuple[Dict, pd.DataFrame]:
    """
    Random search hyperparameter tuning.

    Args:
        X: Feature matrix with 'year' column
        y: Target values
        param_space: Parameter distributions (default: DEFAULT_PARAM_SPACE)
        n_iter: Number of random samples
        min_train_years: Minimum Olympics for training
        metric: Evaluation metric
        random_state: Random seed
        verbose: Print progress

    Returns:
        Tuple of (best_params, results_df)
    """
    if param_space is None:
        param_space = DEFAULT_PARAM_SPACE

    # Create CV splits
    cv = TimeSeriesOlympicsSplit(min_train_years=min_train_years)
    splits = cv.split(X)

    if len(splits) == 0:
        raise ValueError("Not enough data for cross-validation")

    if verbose:
        print(f"Running random search with {n_iter} iterations, {len(splits)} CV folds")

    # Sample parameters
    param_list = list(ParameterSampler(param_space, n_iter=n_iter, random_state=random_state))

    results = []
    best_score = float("inf")
    best_params = None

    for i, params in enumerate(param_list):
        result = evaluate_xgb_params(X, y, params, splits, metric=metric)

        results.append({
            "iteration": i + 1,
            f"mean_{metric}": result["mean"],
            f"std_{metric}": result["std"],
            **params
        })

        if result["mean"] < best_score:
            best_score = result["mean"]
            best_params = params
            if verbose:
                print(f"  [{i+1}/{n_iter}] New best: {metric}={result['mean']:.4f} ± {result['std']:.4f}")
        elif verbose and (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n_iter}] Current best: {metric}={best_score:.4f}")

    results_df = pd.DataFrame(results).sort_values(f"mean_{metric}")

    return best_params, results_df


def tune_grid_search(
    X: pd.DataFrame,
    y: pd.Series,
    param_grid: Dict = None,
    min_train_years: int = 2,
    metric: str = "rmse",
    verbose: bool = True
) -> Tuple[Dict, pd.DataFrame]:
    """
    Grid search hyperparameter tuning.

    Args:
        X: Feature matrix with 'year' column
        y: Target values
        param_grid: Parameter grid (default: smaller grid)
        min_train_years: Minimum Olympics for training
        metric: Evaluation metric
        verbose: Print progress

    Returns:
        Tuple of (best_params, results_df)
    """
    if param_grid is None:
        # Smaller default grid for grid search
        param_grid = {
            "max_depth": [3, 4, 5],
            "learning_rate": [0.05, 0.1],
            "n_estimators": [50, 100, 150],
            "subsample": [0.8],
            "colsample_bytree": [0.8],
        }

    # Create CV splits
    cv = TimeSeriesOlympicsSplit(min_train_years=min_train_years)
    splits = cv.split(X)

    if len(splits) == 0:
        raise ValueError("Not enough data for cross-validation")

    param_list = list(ParameterGrid(param_grid))
    n_total = len(param_list)

    if verbose:
        print(f"Running grid search with {n_total} combinations, {len(splits)} CV folds")

    results = []
    best_score = float("inf")
    best_params = None

    for i, params in enumerate(param_list):
        result = evaluate_xgb_params(X, y, params, splits, metric=metric)

        results.append({
            "iteration": i + 1,
            f"mean_{metric}": result["mean"],
            f"std_{metric}": result["std"],
            **params
        })

        if result["mean"] < best_score:
            best_score = result["mean"]
            best_params = params
            if verbose:
                print(f"  [{i+1}/{n_total}] New best: {metric}={result['mean']:.4f} ± {result['std']:.4f}")
        elif verbose and (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n_total}] Current best: {metric}={best_score:.4f}")

    results_df = pd.DataFrame(results).sort_values(f"mean_{metric}")

    return best_params, results_df


def tune_optuna(
    X: pd.DataFrame,
    y: pd.Series,
    param_space: Dict = None,
    n_trials: int = 50,
    min_train_years: int = 2,
    metric: str = "rmse",
    random_state: int = 42,
    verbose: bool = True
) -> Tuple[Dict, pd.DataFrame]:
    """
    Bayesian optimization using Optuna.

    Args:
        X: Feature matrix with 'year' column
        y: Target values
        param_space: Parameter ranges (default: OPTUNA_PARAM_SPACE)
        n_trials: Number of optimization trials
        min_train_years: Minimum Olympics for training
        metric: Evaluation metric
        random_state: Random seed
        verbose: Print progress

    Returns:
        Tuple of (best_params, results_df)
    """
    if not OPTUNA_AVAILABLE:
        raise ImportError(
            "Optuna is not installed. Install with: pip install optuna\n"
            "Or use --method random or --method grid"
        )

    if param_space is None:
        param_space = OPTUNA_PARAM_SPACE

    # Create CV splits
    cv = TimeSeriesOlympicsSplit(min_train_years=min_train_years)
    splits = cv.split(X)

    if len(splits) == 0:
        raise ValueError("Not enough data for cross-validation")

    if verbose:
        print(f"Running Optuna optimization with {n_trials} trials, {len(splits)} CV folds")

    # Optuna objective function
    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", *param_space["max_depth"]),
            "learning_rate": trial.suggest_float("learning_rate", *param_space["learning_rate"], log=True),
            "n_estimators": trial.suggest_int("n_estimators", *param_space["n_estimators"]),
            "subsample": trial.suggest_float("subsample", *param_space["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *param_space["colsample_bytree"]),
            "min_child_weight": trial.suggest_int("min_child_weight", *param_space["min_child_weight"]),
            "reg_alpha": trial.suggest_float("reg_alpha", *param_space["reg_alpha"], log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", *param_space["reg_lambda"], log=True),
        }

        result = evaluate_xgb_params(X, y, params, splits, metric=metric)
        return result["mean"]

    # Create study
    sampler = TPESampler(seed=random_state)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    # Suppress Optuna logging unless verbose
    if not verbose:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    else:
        optuna.logging.set_verbosity(optuna.logging.INFO)

    # Optimize
    study.optimize(objective, n_trials=n_trials, show_progress_bar=verbose)

    # Extract results
    best_params = study.best_params

    results = []
    for trial in study.trials:
        results.append({
            "iteration": trial.number + 1,
            f"mean_{metric}": trial.value,
            **trial.params
        })

    results_df = pd.DataFrame(results).sort_values(f"mean_{metric}")

    if verbose:
        print(f"\nBest trial: {metric}={study.best_value:.4f}")

    return best_params, results_df


class HyperparameterTuner:
    """
    High-level interface for hyperparameter tuning.

    Supports tuning for both points predictor and placement predictor.
    """

    def __init__(
        self,
        method: str = "random",
        n_iter: int = 50,
        min_train_years: int = 2,
        metric: str = "rmse",
        random_state: int = 42
    ):
        """
        Args:
            method: Tuning method ("random", "grid", "optuna")
            n_iter: Number of iterations/trials
            min_train_years: Minimum Olympics for training
            metric: Evaluation metric
            random_state: Random seed
        """
        self.method = method
        self.n_iter = n_iter
        self.min_train_years = min_train_years
        self.metric = metric
        self.random_state = random_state

    def tune_points_predictor(
        self,
        panel: pd.DataFrame,
        verbose: bool = True
    ) -> Tuple[Dict, pd.DataFrame]:
        """
        Tune hyperparameters for points predictor.

        Args:
            panel: Panel data with Year, Country, Category, Points columns
            verbose: Print progress

        Returns:
            Tuple of (best_params, results_df)
        """
        from .features import FeatureEngineer

        if verbose:
            print("Preparing features for points predictor...")

        # Prepare features
        fe = FeatureEngineer(lookback_olympics=6)
        X, y, metadata = fe.prepare_training_data(panel)

        # Add year for CV splitting
        X = X.copy()
        X["year"] = metadata["Year"].values

        if verbose:
            print(f"  Features: {len(X)} samples, {len(X.columns) - 1} features")
            years = sorted(X["year"].unique())
            print(f"  Olympics: {years}")

        return self._tune(X, y, verbose=verbose)

    def tune_placement_predictor(
        self,
        panel: pd.DataFrame = None,
        target: str = "placement_mean",
        verbose: bool = True
    ) -> Tuple[Dict, pd.DataFrame]:
        """
        Tune hyperparameters for placement predictor.

        Args:
            panel: Placement panel (loads default if None)
            target: Target variable ("placement_mean", "placement_std", "entry_count")
            verbose: Print progress

        Returns:
            Tuple of (best_params, results_df)
        """
        from .placement_data import build_placement_panel
        from .placement_predictor import PlacementPredictor

        if panel is None:
            panel = build_placement_panel()

        if verbose:
            print(f"Preparing features for placement predictor (target: {target})...")

        # Create predictor instance to use its feature engineering
        predictor = PlacementPredictor(lookback_olympics=6, random_state=self.random_state)

        # Create features
        features_df = predictor._create_features(panel)

        # Merge with targets
        merged = features_df.merge(
            panel[["year", "noc", "category", "placement_mean", "placement_std", "entry_count"]],
            on=["year", "noc", "category"],
            how="left"
        )

        # Prepare feature matrix
        metadata_cols = ["year", "noc", "category"]
        target_cols = ["placement_mean", "placement_std", "entry_count"]
        feature_cols = [c for c in merged.columns if c not in metadata_cols + target_cols]

        X = merged[feature_cols + ["year"]].copy()
        X[feature_cols] = X[feature_cols].fillna(-1)

        # Get target (filter to valid values)
        if target == "placement_mean":
            valid = merged["placement_mean"].notna()
        elif target == "placement_std":
            valid = merged["placement_std"].notna() & (merged["placement_std"] > 0)
        else:
            valid = pd.Series(True, index=merged.index)

        X = X[valid].reset_index(drop=True)
        y = merged.loc[valid, target].fillna(0).reset_index(drop=True)

        if verbose:
            print(f"  Features: {len(X)} samples, {len(feature_cols)} features")
            years = sorted(X["year"].unique())
            print(f"  Olympics: {years}")

        return self._tune(X, y, verbose=verbose)

    def _tune(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        verbose: bool = True
    ) -> Tuple[Dict, pd.DataFrame]:
        """Run tuning with configured method."""
        if self.method == "random":
            return tune_random_search(
                X, y,
                n_iter=self.n_iter,
                min_train_years=self.min_train_years,
                metric=self.metric,
                random_state=self.random_state,
                verbose=verbose
            )
        elif self.method == "grid":
            return tune_grid_search(
                X, y,
                min_train_years=self.min_train_years,
                metric=self.metric,
                verbose=verbose
            )
        elif self.method == "optuna":
            return tune_optuna(
                X, y,
                n_trials=self.n_iter,
                min_train_years=self.min_train_years,
                metric=self.metric,
                random_state=self.random_state,
                verbose=verbose
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def save_results(
        self,
        best_params: Dict,
        results_df: pd.DataFrame,
        output_dir: str,
        model_name: str = "tuning"
    ):
        """
        Save tuning results.

        Args:
            best_params: Best hyperparameters
            results_df: All results
            output_dir: Output directory
            model_name: Name prefix for files
        """
        os.makedirs(output_dir, exist_ok=True)

        # Save best params
        params_path = os.path.join(output_dir, f"{model_name}_best_params.json")
        with open(params_path, "w") as f:
            json.dump(best_params, f, indent=2)

        # Save all results
        results_path = os.path.join(output_dir, f"{model_name}_results.csv")
        results_df.to_csv(results_path, index=False)

        print(f"Saved best params to {params_path}")
        print(f"Saved all results to {results_path}")


def build_points_panel() -> pd.DataFrame:
    """
    Build aggregated points panel from placement data.

    Returns:
        pd.DataFrame: Panel with Year, Country, Category, Points columns
    """
    from .placement_data import load_placement_data, SPORT_TO_CATEGORY

    # Load raw data
    df = load_placement_data()

    # Filter to medal placements
    medals = df[df["placement"].isin([1, 2, 3])].copy()

    # Create medal columns
    medals["gold"] = (medals["placement"] == 1).astype(int)
    medals["silver"] = (medals["placement"] == 2).astype(int)
    medals["bronze"] = (medals["placement"] == 3).astype(int)

    # Aggregate by year, noc, category
    panel = medals.groupby(["year", "noc", "category"]).agg({
        "gold": "sum",
        "silver": "sum",
        "bronze": "sum"
    }).reset_index()

    # Calculate fantasy points
    panel["points"] = panel["gold"] * 3 + panel["silver"] * 2 + panel["bronze"] * 1

    # Expand to full panel
    years = panel["year"].unique()
    nocs = panel["noc"].unique()
    categories = panel["category"].dropna().unique()

    full_index = pd.MultiIndex.from_product(
        [years, nocs, categories],
        names=["year", "noc", "category"]
    )
    full_panel = pd.DataFrame(index=full_index).reset_index()

    panel = full_panel.merge(
        panel,
        on=["year", "noc", "category"],
        how="left"
    ).fillna(0)

    # Convert to expected column names
    panel = panel.rename(columns={
        "year": "Year",
        "noc": "Country",
        "category": "Category",
        "points": "Points"
    })

    # Ensure int types
    panel["Points"] = panel["Points"].astype(int)

    return panel


def run_tuning(
    model: str = "placement",
    target: str = "placement_mean",
    method: str = "random",
    n_iter: int = 50,
    output_dir: str = "models",
    verbose: bool = True
) -> Tuple[Dict, pd.DataFrame]:
    """
    Run hyperparameter tuning.

    Args:
        model: Model type ("points", "placement")
        target: Target variable for placement model
        method: Tuning method ("random", "grid", "optuna")
        n_iter: Number of iterations/trials
        output_dir: Output directory for results
        verbose: Print progress

    Returns:
        Tuple of (best_params, results_df)
    """
    tuner = HyperparameterTuner(
        method=method,
        n_iter=n_iter,
        min_train_years=2,
        metric="rmse",
        random_state=42
    )

    if model == "points":
        # Build panel from placement data
        panel = build_points_panel()
        if verbose:
            print(f"Built panel: {len(panel)} rows, {panel['Year'].nunique()} Olympics")

        best_params, results_df = tuner.tune_points_predictor(panel, verbose=verbose)
        model_name = "points"

    elif model == "placement":
        from .placement_data import build_placement_panel
        panel = build_placement_panel()

        best_params, results_df = tuner.tune_placement_predictor(
            panel, target=target, verbose=verbose
        )
        model_name = f"placement_{target}"

    else:
        raise ValueError(f"Unknown model: {model}")

    # Save results
    tuner.save_results(best_params, results_df, output_dir, model_name)

    # Print summary
    if verbose:
        print("\n" + "=" * 50)
        print("BEST HYPERPARAMETERS")
        print("=" * 50)
        for k, v in best_params.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.6f}")
            else:
                print(f"  {k}: {v}")
        print("=" * 50)

    return best_params, results_df


if __name__ == "__main__":
    # Example: tune placement predictor
    print("Tuning placement predictor (placement_mean target)...")
    best_params, results = run_tuning(
        model="placement",
        target="placement_mean",
        method="random",
        n_iter=30,
        verbose=True
    )
