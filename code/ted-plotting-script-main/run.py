import json
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from pathlib import Path
from scipy import stats
import sys
import warnings
import random
from math import comb

from sklearn.metrics import auc as auc
import copy

from utils import setup_plots_directory, load_and_process_all_models, filter_dataframe_by_difficulty
# Updated imports: removed sample-level and old comparison functions
from plots import (
    create_mean_progress_dataset_level,
    create_pass_at_k_dataset_level,
    analyze_maximum_values,
    create_maximum_metrics_dataset_level,
    create_all_dataset_level_summary
)

warnings.filterwarnings('ignore')

plt.style.use('default')
plt.rcParams['figure.figsize'] = [10, 6]
plt.rcParams['font.size'] = 10


def main():
    """Main analysis function for discovered models (dataset-level only)."""
    use_median = False
    base_dir = "tau2bench/airline/"
    difficulty = None  # Options: None, 'easy'
    if len(sys.argv) > 1:
        for arg in sys.argv[1:]:
            if arg.lower() in ['median', 'med']:
                use_median = True
                print("Using MEDIAN with confidence intervals")
            elif arg.lower() in ['mean']:
                use_median = False
                print("Using mean with confidence intervals")
            elif arg.lower() in ['easy', 'special']:
                print(f"Difficulty filtering ('{arg}')")
                difficulty = arg.lower()
            elif os.path.exists(arg):
                base_dir = arg
                print(f"Using custom base directory: {base_dir}")
            else:
                print(f"Unknown argument '{arg}'. Use 'mean', 'median', or a valid directory path.")

    if not use_median and 'median' not in [a.lower() for a in sys.argv[1:]]:
        print("Using mean with confidence intervals (default)")

    print(f"Loading and processing data from {base_dir}...")

    plots_dir = setup_plots_directory(base_dir)
        
    print(f"Plots will be saved to: {plots_dir}")

    df, pass_k_df = load_and_process_all_models(base_dir)
    
    if difficulty:
        print(f"Applying difficulty filter: {difficulty}")
        df = filter_dataframe_by_difficulty(df, difficulty)
        pass_k_df = filter_dataframe_by_difficulty(pass_k_df, difficulty)
        
    if len(df) == 0:
        print("No data found! Check paths and directory structure.")
        return

    print(f"Loaded {len(df)} data points")
    print(f"Models: {', '.join(df['model'].unique())}")
    print("Counts per (model, agent_type):")
    print(df.groupby(['model', 'agent_type']).size())

    print("\nComputing maximum metrics distributions")
    max_values_df = analyze_maximum_values(df, use_median, plots_dir)

    print("\nUnified dataset-level summary figure")
    create_all_dataset_level_summary(df, pass_k_df, max_values_df, use_median, plots_dir, save_pdf=True, difficulty=difficulty)

    print("Done.")


if __name__ == "__main__":
    main()