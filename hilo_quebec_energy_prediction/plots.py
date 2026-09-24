"""
Reusable plotting functions for model evaluation and reporting.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger

def plot_actual_vs_predicted(
    y_true: pd.Series, 
    y_pred: np.ndarray, 
    save_path: Path = None
) -> None:
    """Plot actual vs predicted values with a regression line."""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.3, color='#101692', edgecolor='none')
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    # Regression line
    sns.regplot(x=y_true, y=y_pred, scatter=False, ax=ax, color='#35b74b', label='Trend')
    
    ax.set_xlabel('Actual Energy Consumption (kWh)', fontsize=12)
    ax.set_ylabel('Predicted Energy Consumption (kWh)', fontsize=12)
    ax.set_title('Actual vs Predicted Energy Consumption', fontsize=14)
    ax.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.success(f"Plot saved to {save_path}")
    
    plt.show()

def plot_feature_importance(
    model, 
    feature_names: list, 
    top_n: int = 15, 
    save_path: Path = None
) -> None:
    """Plot top N feature importances from a tree-based model."""
    try:
        importances = model.feature_importances_
    except AttributeError:
        logger.warning("Model does not have feature_importances_ attribute.")
        return
        
    # Create DataFrame and sort
    feat_imp = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=True).tail(top_n)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=feat_imp, palette='viridis', ax=ax)
    
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)
    ax.set_title(f'Top {top_n} Feature Importances', fontsize=14)
    plt.grid(axis='x', alpha=0.3)
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.success(f"Feature importance plot saved to {save_path}")
    
    plt.show()