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

from metrics import maximum_progress_normturn, calculate_pass_at_k


warnings.filterwarnings('ignore')


EASY_SAMPLES = [
    'multiturnmessage_0','multiturnmessage_3','multiturnmessage_4','multiturnmessage_6',
    'multiturnmessage_10','multiturnmessage_13','multiturnmessage_15','multiturnmessage_19',
    'multiturnmessage_25','multiturnmessage_28','multiturnmessage_30','multiturnmessage_31',
    'multiturnmessage_45','multiturnmessage_46','multiturnmessage_47'
]

SPECIAL_SAMPLES = [
    'multiturnmessage_7', 'multiturnmessage_14', 'multiturnmessage_21', 'multiturnmessage_23', 'multiturnmessage_29'
]

def discover_models_and_agent_types(base_dir):
    """Dynamically discover available models and agent types from directory structure"""
    models = []
    agent_types = set()
    
    if not os.path.exists(base_dir):
        print(f"Base directory {base_dir} not found!")
        return [], []
    
    # Scan for model directories
    for item in os.listdir(base_dir):
        model_path = os.path.join(base_dir, item)
        if os.path.isdir(model_path):
            models.append(item)
            
            # Scan for agent type directories within each model
            for agent_item in os.listdir(model_path):
                agent_path = os.path.join(model_path, agent_item)
                if os.path.isdir(agent_path):
                    agent_types.add(agent_item)
    
    models = sorted(models)
    agent_types = sorted(list(agent_types))
    
    print(f"Discovered {len(models)} models: {models}")
    print(f"Discovered {len(agent_types)} agent types: {agent_types}")
    
    return models, agent_types

def generate_model_colors(models):
    """Generate colors for models using matplotlib default cycle"""
    default_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    colors = [default_colors[i % len(default_colors)] for i in range(len(models))]
    return dict(zip(models, colors))

# MODIFY: add optional difficulty argument (backward compatible)
def setup_plots_directory(base_dir):
    if not base_dir.startswith('/'):
        base_dir = os.path.join(os.getcwd(), base_dir)
    plots_dir = os.path.join(base_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    return plots_dir

# ADD: filtering helper
def filter_dataframe_by_difficulty(df, difficulty):
    if difficulty == 'easy':
        return df[df['sample_id'].isin(EASY_SAMPLES)]
    if difficulty == 'special':
        return df[df['sample_id'].isin(SPECIAL_SAMPLES)]
    raise ValueError("difficulty must be 'easy' or None")

def load_and_process_all_models(base_dir="json_files"):
    """Load JSON data for all discovered models and calculate pass@k"""
    if not base_dir.startswith('/'):
        base_dir = os.path.join(os.getcwd(), base_dir)
    
    models, agent_types = discover_models_and_agent_types(base_dir)
    
    if not models or not agent_types:
        print("No models or agent types found in the directory structure!")
        return pd.DataFrame()
    
    # Store all runs for each sample to calculate pass@k
    sample_runs = {}  # Key: (model, agent_type, sample_id), Value: list of completion results
    all_data = []
    
    for model in models:
        print(f"Processing {model}...")
        
        for agent_type in agent_types:
            json_dir = os.path.join(base_dir, model, agent_type)
            
            if not os.path.exists(json_dir):
                print(f"  Warning: Directory {json_dir} not found")
                continue
                
            json_files = [f for f in os.listdir(json_dir) if f.endswith('.json')]
            print(f"  Found {len(json_files)} {agent_type} files")
            
            for json_file in json_files:
                filepath = os.path.join(json_dir, json_file)
                
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                    
                    if 'samples' in data:
                        for sample in data['samples']:
                            sample_id = sample.get('id', 'unknown')
                            
                            if 'scores' in sample and 'model_graded_fact_subgoals_auc' in sample['scores']:
                                auc_data = sample['scores']['model_graded_fact_subgoals_auc']
                                if 'value' in auc_data and isinstance(auc_data['value'], dict):
                                    auc_score = auc_data['value'].get('AUC', 0)
                                    progress_score = auc_data['value'].get('progress_last', 0)
                                    
                                    max_progress_normturn_res = maximum_progress_normturn(auc_data['metadata']['norm_progress_perturn'])

                                    # Store completion result for pass@k calculation
                                    key = (model, agent_type, sample_id)
                                    if key not in sample_runs:
                                        sample_runs[key] = []

                                    completion_status = 1 if progress_score >= 1.0 else 0
                                    sample_runs[key].append(completion_status)

                                    all_data.append({
                                        'model': model,
                                        'agent_type': agent_type,
                                        'sample_id': sample_id,
                                        'filename': json_file,
                                        'AUC': auc_score,
                                        'progress_last': progress_score,
                                        'maxprogress_minturn': max_progress_normturn_res
                                    })
                
                except Exception as e:
                    print(f"    Error processing {json_file}: {e}")
    
    print(f"Calculating pass@k metrics...")
    pass_k_data = []
    
    for (model, agent_type, sample_id), completion_results in sample_runs.items():
        pass_k_value = calculate_pass_at_k(completion_results)
        pass_k_data.append({
            'model': model,
            'agent_type': agent_type,
            'sample_id': sample_id,
            'pass_at_k': pass_k_value,
            'num_trials': len(completion_results),
            'num_completions': sum(completion_results)
        })
    
    # Convert to DataFrames
    main_df = pd.DataFrame(all_data)
    pass_k_df = pd.DataFrame(pass_k_data)
    
    return main_df, pass_k_df
