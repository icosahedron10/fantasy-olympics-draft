"""
Budget-constrained optimizer for Winter Olympics fantasy draft.

Implements integer programming solver for roster selection with:
- Budget constraint (≤$100)
- Team size constraint (≤10 countries)
- Monte Carlo sampling for stochastic rosters
- Risk-aware portfolio optimization
"""

import pandas as pd
import numpy as np
from scipy.optimize import linprog

# Constants for risk calculations
EPSILON = 0.01  # Small constant to avoid division by zero in Sharpe ratio
RISK_PENALTY = 0.5  # Risk adjustment factor for minimum variance strategy


class DraftOptimizer:
    """
    Optimizer for fantasy draft roster selection.
    
    Solves budget-constrained optimization problem to maximize expected points.
    """
    
    def __init__(self, max_countries=10, max_budget=100):
        """
        Initialize optimizer.
        
        Args:
            max_countries: Maximum number of countries to select
            max_budget: Maximum budget to spend
        """
        self.max_countries = max_countries
        self.max_budget = max_budget
    
    def optimize(self, predictions, country_costs):
        """
        Find optimal roster using greedy approximation.
        
        Args:
            predictions: DataFrame with country predictions and points
            country_costs: Dict mapping country names to costs
            
        Returns:
            dict: Optimal roster with selected countries and metrics
        """
        # Calculate value per dollar for each country
        available_countries = []
        
        for _, row in predictions.iterrows():
            country = row["Country"]
            points = row["Total_Points"]
            
            if country in country_costs:
                cost = country_costs[country]
                value_per_dollar = points / cost if cost > 0 else 0
                
                available_countries.append({
                    "Country": country,
                    "Points": points,
                    "Cost": cost,
                    "Value_Per_Dollar": value_per_dollar
                })
        
        # Sort by value per dollar
        available_countries.sort(key=lambda x: x["Value_Per_Dollar"], reverse=True)
        
        # Greedy selection
        selected = []
        total_cost = 0
        total_points = 0
        
        for country in available_countries:
            if len(selected) >= self.max_countries:
                break
            
            if total_cost + country["Cost"] <= self.max_budget:
                selected.append(country)
                total_cost += country["Cost"]
                total_points += country["Points"]
        
        return {
            "selected_countries": selected,
            "total_points": total_points,
            "total_cost": total_cost,
            "num_countries": len(selected),
        }
    
    def monte_carlo_optimize(self, predictions_with_uncertainty, country_costs, 
                            n_samples=1000, risk_metric="std"):
        """
        Generate multiple roster options using Monte Carlo sampling.
        
        Args:
            predictions_with_uncertainty: DataFrame with mean and std predictions
            country_costs: Dict mapping country names to costs
            n_samples: Number of Monte Carlo samples
            risk_metric: Risk metric to consider ("std", "var", "cvar")
            
        Returns:
            list: List of roster options with expected returns and risk metrics
        """
        np.random.seed(42)
        
        rosters = []
        
        for sample_idx in range(n_samples):
            # Sample predictions from distribution
            sampled_predictions = []
            
            for _, row in predictions_with_uncertainty.iterrows():
                country = row["Country"]
                mean_points = row["Mean_Points"]
                std_points = row["Std_Points"]
                
                # Sample from normal distribution
                sampled_points = np.random.normal(mean_points, std_points)
                sampled_points = max(0, sampled_points)
                
                sampled_predictions.append({
                    "Country": country,
                    "Total_Points": sampled_points,
                    "Mean_Points": mean_points,
                    "Std_Points": std_points,
                })
            
            sampled_df = pd.DataFrame(sampled_predictions)
            
            # Optimize for this sample
            roster = self.optimize(sampled_df, country_costs)
            
            # Calculate risk metrics
            selected_countries = [c["Country"] for c in roster["selected_countries"]]
            risk_data = predictions_with_uncertainty[
                predictions_with_uncertainty["Country"].isin(selected_countries)
            ]
            
            total_std = np.sqrt((risk_data["Std_Points"] ** 2).sum())
            
            roster["total_std"] = total_std
            roster["sharpe_ratio"] = roster["total_points"] / total_std if total_std > 0 else 0
            roster["sample_idx"] = sample_idx
            
            rosters.append(roster)
        
        return rosters
    
    def get_risk_aware_rosters(self, predictions_with_uncertainty, country_costs,
                               n_rosters=5):
        """
        Generate risk-aware roster alternatives.
        
        Creates rosters optimizing different risk/return tradeoffs:
        - Maximum expected return
        - Maximum Sharpe ratio (return/risk)
        - Minimum variance
        - Conservative (high P25)
        - Aggressive (high P75)
        
        Args:
            predictions_with_uncertainty: DataFrame with prediction statistics
            country_costs: Dict mapping country names to costs
            n_rosters: Number of rosters to generate
            
        Returns:
            list: List of roster dictionaries with different risk profiles
        """
        rosters = []
        
        # 1. Maximum expected return (standard optimization)
        max_return_pred = predictions_with_uncertainty[["Country", "Mean_Points"]].copy()
        max_return_pred = max_return_pred.rename(columns={"Mean_Points": "Total_Points"})
        roster_max_return = self.optimize(max_return_pred, country_costs)
        roster_max_return["strategy"] = "Max Expected Return"
        rosters.append(roster_max_return)
        
        # 2. Maximum Sharpe ratio (return per unit risk)
        sharpe_pred = predictions_with_uncertainty.copy().reset_index(drop=True)
        sharpe_pred["Sharpe"] = (
            sharpe_pred["Mean_Points"].values /
            (sharpe_pred["Std_Points"].values + EPSILON)  # Add small constant to avoid div by 0
        )
        
        available_countries = []
        for _, row in sharpe_pred.iterrows():
            country = row["Country"]
            if country in country_costs:
                cost = country_costs[country]
                sharpe = row["Sharpe"]
                
                available_countries.append({
                    "Country": country,
                    "Points": row["Mean_Points"],
                    "Cost": cost,
                    "Sharpe": sharpe,
                    "Value_Per_Dollar": sharpe / cost if cost > 0 else 0
                })
        
        available_countries.sort(key=lambda x: x["Value_Per_Dollar"], reverse=True)
        
        selected = []
        total_cost = 0
        total_points = 0
        
        for country in available_countries:
            if len(selected) >= self.max_countries:
                break
            if total_cost + country["Cost"] <= self.max_budget:
                selected.append(country)
                total_cost += country["Cost"]
                total_points += country["Points"]
        
        roster_sharpe = {
            "selected_countries": selected,
            "total_points": total_points,
            "total_cost": total_cost,
            "num_countries": len(selected),
            "strategy": "Max Sharpe Ratio"
        }
        rosters.append(roster_sharpe)
        
        # 3. Conservative (optimize P20 or P25)
        conservative_col = "P20_Points" if "P20_Points" in predictions_with_uncertainty.columns else "P25_Points"
        if conservative_col in predictions_with_uncertainty.columns:
            conservative_pred = predictions_with_uncertainty[["Country", conservative_col]].copy()
            conservative_pred = conservative_pred.rename(columns={conservative_col: "Total_Points"})
            roster_conservative = self.optimize(conservative_pred, country_costs)
            roster_conservative["strategy"] = f"Conservative ({conservative_col.replace('_Points', '')})"
            rosters.append(roster_conservative)

        # 4. Aggressive (optimize P80 or P75)
        aggressive_col = "P80_Points" if "P80_Points" in predictions_with_uncertainty.columns else "P75_Points"
        if aggressive_col in predictions_with_uncertainty.columns:
            aggressive_pred = predictions_with_uncertainty[["Country", aggressive_col]].copy()
            aggressive_pred = aggressive_pred.rename(columns={aggressive_col: "Total_Points"})
            roster_aggressive = self.optimize(aggressive_pred, country_costs)
            roster_aggressive["strategy"] = f"Aggressive ({aggressive_col.replace('_Points', '')})"
            rosters.append(roster_aggressive)
        
        # 5. Minimum variance (risk-adjusted return)
        min_var_pred = predictions_with_uncertainty.copy().reset_index(drop=True)
        # Penalize expected return by half the standard deviation to favor lower volatility
        min_var_pred["Adjusted_Points"] = (
            min_var_pred["Mean_Points"].values - RISK_PENALTY * min_var_pred["Std_Points"].values
        )
        min_var_pred = min_var_pred[["Country", "Adjusted_Points"]].copy()
        min_var_pred = min_var_pred.rename(columns={"Adjusted_Points": "Total_Points"})
        roster_min_var = self.optimize(min_var_pred, country_costs)
        roster_min_var["strategy"] = "Minimum Variance"
        rosters.append(roster_min_var)
        
        return rosters[:n_rosters]
    
    def analyze_monte_carlo_results(self, mc_rosters):
        """
        Analyze Monte Carlo roster results.
        
        Args:
            mc_rosters: List of rosters from monte_carlo_optimize
            
        Returns:
            dict: Summary statistics of roster performance
        """
        if len(mc_rosters) == 0:
            return {}
        
        total_points = [r["total_points"] for r in mc_rosters]
        total_costs = [r["total_cost"] for r in mc_rosters]
        sharpe_ratios = [r["sharpe_ratio"] for r in mc_rosters]
        
        # Count country frequency
        country_freq = {}
        for roster in mc_rosters:
            for country_info in roster["selected_countries"]:
                country = country_info["Country"]
                country_freq[country] = country_freq.get(country, 0) + 1
        
        # Sort by frequency
        most_selected = sorted(
            country_freq.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:10]
        
        return {
            "mean_points": np.mean(total_points),
            "std_points": np.std(total_points),
            "min_points": np.min(total_points),
            "max_points": np.max(total_points),
            "mean_cost": np.mean(total_costs),
            "mean_sharpe": np.mean(sharpe_ratios),
            "most_selected_countries": most_selected,
        }
