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


warnings.filterwarnings('ignore')

def maximum_progress_normturn(norm_progress_list_):
    progress_list = norm_progress_list_.copy()
    # Find the maximum value
    max_value = max(progress_list)
    
    # Find the first occurrence (earliest) of the maximum value using iteration
    earliest_max_index = None
    for i, value in enumerate(progress_list):
        if value == max_value:
            earliest_max_index = i
            break
    
    # Divide max value by (index + 1)
    result = max_value / (earliest_max_index + 1)

    return result

def calculate_pass_at_k(completion_results, k=None):
    """
    Calculate pass@k metric for a given set of completion results.
    
    Args:
        completion_results: List of completion status (1 for complete, 0 for incomplete)
        k: Number of attempts to consider (if None, uses all available attempts)
    
    Returns:
        float: pass@k value
    """
    n = len(completion_results)
    
    if n == 0:
        return 0.0
    
    # If k is not specified, use all attempts (k = n)
    if k is None:
        k = n
    
    # Count number of completed runs
    c = sum(completion_results)
    
    # print(f"DEBUG pass@k: n={n}, c={c}, k={k}, completion_results={completion_results}")
    
    # Calculate pass@k using the formula: 1 - (comb(n-c, k)/comb(n, k))
    try:
        if n < k or (n - c) < 0:
            return 0.0
        
        pass_k = 1 - (comb(n - c, k) / comb(n, k))
        # print(f"Final pass@k calculation: n={n}, c={c}, k={k}, pass@k={pass_k}")
        return pass_k
    except (ValueError, ZeroDivisionError):
        print(f"Error in pass@k calculation: n={n}, c={c}, k={k}")
        return 0.0


def calculate_confidence_interval(data, confidence=0.95, use_median=False):
    """Calculate confidence interval using scipy.stats"""
    if len(data) == 0:
        return 0, 0, 0
    
    data = np.array(data)
    
    if len(data) == 1:
        return data[0], data[0], data[0]
    
    if use_median:
        # Use scipy bootstrap for median confidence interval
        res = stats.bootstrap((data,), np.median, confidence_level=confidence, random_state=42)
        median = np.median(data)
        return median, res.confidence_interval.low, res.confidence_interval.high
    else:
        # Use scipy t-interval for mean confidence interval
        mean = np.mean(data)
        interval = stats.t.interval(confidence, len(data)-1, loc=mean, scale=stats.sem(data))
        return mean, interval[0], interval[1]
