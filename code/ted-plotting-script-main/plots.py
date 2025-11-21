import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd

from decimal import Decimal, ROUND_HALF_UP

from utils import generate_model_colors
from metrics import calculate_confidence_interval

plt.style.use('default')
plt.rcParams['figure.figsize'] = [10, 6]
plt.rcParams['font.size'] = 10


def _ci_stats(values, use_median):
    if len(values) == 0:
        return 0.0, 0.0, 0.0
    c, lo, hi = calculate_confidence_interval(values, use_median=use_median)
    return c, c - lo, hi - c  # central, lower_err, upper_err


def create_mean_progress_dataset_level(df, use_median=False, plots_dir="."):
    models = df['model'].unique()
    model_colors = generate_model_colors(models)
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    width = 0.35
    x = np.arange(len(models))
    tag = "Median" if use_median else "Mean"

    expert_stats, non_stats = [], []
    for m in models:
        md = df[df['model'] == m]
        e = md[md['agent_type'] == 'expert']['progress_last'].values
        n = md[md['agent_type'] == 'nonexpert']['progress_last'].values
        expert_stats.append(_ci_stats(e, use_median))
        non_stats.append(_ci_stats(n, use_median))

    e_vals, e_l, e_u = zip(*expert_stats)
    n_vals, n_l, n_u = zip(*non_stats)

    def _plot(ax, title, e_vals, e_l, e_u, n_vals, n_l, n_u, ylabel):
        ax.bar(x - width/2, e_vals, width,
               yerr=[e_l, e_u], capsize=8, label='Expert',
               color=[model_colors[m] for m in models], edgecolor='black', alpha=0.9)
        ax.bar(x + width/2, n_vals, width,
               yerr=[n_l, n_u], capsize=8, label='Non-Expert',
               color=[model_colors[m] for m in models], edgecolor='black', alpha=0.55, hatch='///')
        ax.set_title(title, fontsize=32, fontweight='bold', pad=20)
        ax.set_ylabel(ylabel, fontsize=32)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', '.') for m in models], fontsize=26)
        ax.set_yticks(np.linspace(0, 1.0, 11))
        ax.set_yticklabels([f"{y:.1f}" for y in np.linspace(0, 1.0, 11)], fontsize=26)
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=26, loc='lower left')
        for i, v in enumerate(e_vals):
            if v > 0:
                ax.text(x[i] - width/2, min(v + e_u[i] + 0.03, 0.97), f'{v:.2f}',
                        ha='center', va='bottom', fontsize=24, fontweight='bold')
        for i, v in enumerate(n_vals):
            if v > 0:
                ax.text(x[i] + width/2, min(v + n_u[i] + 0.03, 0.97), f'{v:.2f}',
                        ha='center', va='bottom', fontsize=24, fontweight='bold')

    _plot(ax,
          f'Dataset-Level Progress Rate ({tag}, 95% CI)',
          e_vals, e_l, e_u, n_vals, n_l, n_u,
          f'{tag} Progress Rate')

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'dataset_level_progress_rate.png'),
                dpi=300, bbox_inches='tight')


def create_pass_at_k_dataset_level(pass_k_df, use_median=False, plots_dir="."):
    models = pass_k_df['model'].unique()
    model_colors = generate_model_colors(models)
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    width = 0.35
    x = np.arange(len(models))
    tag = "Median" if use_median else "Mean"

    expert_stats, non_stats = [], []
    for m in models:
        md = pass_k_df[pass_k_df['model'] == m]
        e = md[md['agent_type'] == 'expert']['pass_at_k'].values
        n = md[md['agent_type'] == 'nonexpert']['pass_at_k'].values
        expert_stats.append(_ci_stats(e, use_median))
        non_stats.append(_ci_stats(n, use_median))

    e_vals, e_l, e_u = zip(*expert_stats)
    n_vals, n_l, n_u = zip(*non_stats)

    def _plot(ax, title, e_vals, e_l, e_u, n_vals, n_l, n_u, ylabel):
        ax.bar(x - width/2, e_vals, width,
               yerr=[e_l, e_u], capsize=8, label='Expert',
               color=[model_colors[m] for m in models], edgecolor='black', alpha=0.9)
        ax.bar(x + width/2, n_vals, width,
               yerr=[n_l, n_u], capsize=8, label='Non-Expert',
               color=[model_colors[m] for m in models], edgecolor='black', alpha=0.55, hatch='///')
        ax.set_title(title, fontsize=32, fontweight='bold', pad=20)
        ax.set_ylabel(ylabel, fontsize=32)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', '.') for m in models], fontsize=26, rotation=30, ha='right')
        ax.set_yticks(np.linspace(0, 1.0, 11))
        ax.set_yticklabels([f"{y:.1f}" for y in np.linspace(0, 1.0, 11)], fontsize=26)
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=26, loc='lower left')
        for i, v in enumerate(e_vals):
            if v > 0:
                ax.text(x[i] - width/2, min(v + e_u[i] + 0.03, 0.97), f'{v:.2f}',
                        ha='center', va='bottom', fontsize=24, fontweight='bold')
        for i, v in enumerate(n_vals):
            if v > 0:
                ax.text(x[i] + width/2, min(v + n_u[i] + 0.03, 0.97), f'{v:.2f}',
                        ha='center', va='bottom', fontsize=24, fontweight='bold')

    _plot(ax,
          f'Dataset-Level Pass@k ({tag}, 95% CI)',
          e_vals, e_l, e_u, n_vals, n_l, n_u,
          f'{tag} Pass@k')

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'dataset_level_pass_at_k.png'),
                dpi=300, bbox_inches='tight')


def analyze_maximum_values(df, use_median=False, plots_dir="."):
    models = df['model'].unique()
    samples = sorted(df['sample_id'].unique())
    rows = []
    for s in samples:
        sd = df[df['sample_id'] == s]
        for m in models:
            sm = sd[sd['model'] == m]
            for a in ['expert', 'nonexpert']:
                ad = sm[sm['agent_type'] == a]
                if len(ad):
                    rows.append({
                        'sample_id': s,
                        'model': m,
                        'agent_type': a,
                        'max_auc': ad['AUC'].max(),
                        'max_progress': ad['progress_last'].max(),
                        'max_maxprogress': ad['maxprogress_minturn'].max()
                    })
    return pd.DataFrame(rows)


def create_maximum_metrics_dataset_level(max_values_df, use_median=False, plots_dir="."):
    models = sorted(max_values_df['model'].unique())
    model_colors = generate_model_colors(models)
    width = 0.35
    x = np.arange(len(models))
    tag = "Median" if use_median else "Mean"

    def _collect(col):
        e_vals, e_l, e_u, n_vals, n_l, n_u = [], [], [], [], [], []
        for m in models:
            e = max_values_df[(max_values_df['model'] == m) & (max_values_df['agent_type'] == 'expert')][col].values
            n = max_values_df[(max_values_df['model'] == m) & (max_values_df['agent_type'] == 'nonexpert')][col].values
            ec, el, eu = _ci_stats(e, use_median)
            nc, nl, nu = _ci_stats(n, use_median)
            e_vals.append(ec); e_l.append(el); e_u.append(eu)
            n_vals.append(nc); n_l.append(nl); n_u.append(nu)
        return e_vals, e_l, e_u, n_vals, n_l, n_u

    (auc_e, auc_e_l, auc_e_u, auc_n, auc_n_l, auc_n_u) = _collect('max_auc')
    (prog_e, prog_e_l, prog_e_u, prog_n, prog_n_l, prog_n_u) = _collect('max_progress')
    (ppt_e, ppt_e_l, ppt_e_u, ppt_n, ppt_n_l, ppt_n_u) = _collect('max_maxprogress')

    fig, axes = plt.subplots(3, 1, figsize=(24, 30))
    ax_auc, ax_prog, ax_ppt = axes.ravel()

    def _plot(ax, title, e_vals, e_l, e_u, n_vals, n_l, n_u, ylabel):
        ax.bar(x - width/2, e_vals, width,
               yerr=[e_l, e_u], capsize=10, label='Expert',
               color=[model_colors[m] for m in models], edgecolor='black', alpha=0.9)
        ax.bar(x + width/2, n_vals, width,
               yerr=[n_l, n_u], capsize=10, label='Non-Expert',
               color=[model_colors[m] for m in models], edgecolor='black', alpha=0.55, hatch='///')
        ax.set_title(title, fontsize=36, fontweight='bold', pad=28)
        ax.set_ylabel(ylabel, fontsize=34)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', '.') for m in models], fontsize=30)
        ax.set_yticks(np.linspace(0, 1.0, 11))
        ax.set_yticklabels([f"{y:.1f}" for y in np.linspace(0, 1.0, 11)], fontsize=30)
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=30, loc='lower left')
        for i, v in enumerate(e_vals):
            if v > 0:
                ax.text(x[i] - width/2, min(v + e_u[i] + 0.03, 0.97), f'{v:.2f}',
                        ha='center', va='bottom', fontsize=28, fontweight='bold')
        for i, v in enumerate(n_vals):
            if v > 0:
                ax.text(x[i] + width/2, min(v + n_u[i] + 0.03, 0.97), f'{v:.2f}',
                        ha='center', va='bottom', fontsize=28, fontweight='bold')

    _plot(ax_auc, f'Max AUC@k ({tag})', auc_e, auc_e_l, auc_e_u, auc_n, auc_n_l, auc_n_u, 'Score')
    _plot(ax_prog, f'Max Progress Rate@k ({tag})', prog_e, prog_e_l, prog_e_u, prog_n, prog_n_l, prog_n_u, 'Score')
    _plot(ax_ppt, f'Max PPT@k ({tag})', ppt_e, ppt_e_l, ppt_e_u, ppt_n, ppt_n_l, ppt_n_u, 'Score')

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'dataset_level_maximum_metrics.png'),
                dpi=300, bbox_inches='tight')


def create_all_dataset_level_summary(df, pass_k_df, max_values_df, use_median=False, plots_dir=".", save_pdf=True, difficulty=None):
    tag = "Median" if use_median else "Mean"
    models = sorted(df['model'].unique())
    model_colors = generate_model_colors(models)
    width = 0.35
    x = np.arange(len(models))

    def _bar_stats(source_df, col):
        e_stats, n_stats = [], []
        for m in models:
            md = source_df[source_df['model'] == m]
            e = md[md['agent_type'] == 'expert'][col].values
            n = md[md['agent_type'] == 'nonexpert'][col].values
            e_stats.append(_ci_stats(e, use_median))
            n_stats.append(_ci_stats(n, use_median))
        e_m, e_l, e_u = zip(*e_stats)
        n_m, n_l, n_u = zip(*n_stats)
        return (e_m, e_l, e_u, n_m, n_l, n_u)

    def _max_collect(col):
        e_vals, e_l, e_u, n_vals, n_l, n_u = [], [], [], [], [], []
        for m in models:
            e = max_values_df[(max_values_df['model'] == m) & (max_values_df['agent_type'] == 'expert')][col].values
            n = max_values_df[(max_values_df['model'] == m) & (max_values_df['agent_type'] == 'nonexpert')][col].values
            ec, el, eu = _ci_stats(e, use_median)
            nc, nl, nu = _ci_stats(n, use_median)
            e_vals.append(ec); e_l.append(el); e_u.append(eu)
            n_vals.append(nc); n_l.append(nl); n_u.append(nu)
        return (e_vals, e_l, e_u, n_vals, n_l, n_u)

    mean_prog_stats = _bar_stats(df, 'progress_last')
    pass_stats = _bar_stats(pass_k_df, 'pass_at_k')
    max_prog_stats = _max_collect('max_progress')
    max_auc_stats = _max_collect('max_auc')
    max_ppt_stats = _max_collect('max_maxprogress')

    fig, axes = plt.subplots(3, 2, figsize=(32, 34))
    axes = axes.ravel()

    def _plot(ax, title, stats, ylabel='Score'):
        e_m, e_l, e_u, n_m, n_l, n_u = stats
        ax.bar(x - width/2, e_m, width,
               yerr=[e_l, e_u], capsize=10, label='Expert',
               color=[model_colors[m] for m in models], edgecolor='black', alpha=0.9)
        ax.bar(x + width/2, n_m, width,
               yerr=[n_l, n_u], capsize=10, label='Non-Expert',
               color=[model_colors[m] for m in models], edgecolor='black', alpha=0.55, hatch='///')
        ax.set_title(title, fontsize=36, pad=32)
        ax.set_ylabel(ylabel, fontsize=32)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', '.') for m in models], fontsize=24)
        ax.set_yticks(np.linspace(0, 1.0, 11))
        ax.set_yticklabels([f"{y:.1f}" for y in np.linspace(0, 1.0, 11)], fontsize=24)
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=24, loc='lower left')
        for i, v in enumerate(e_m):
            if v > 0:
                v = float(Decimal(str(v)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
                ax.text(x[i] - width/2, min(v + e_u[i] + 0.03, 0.97), f'{v:.2f}',
                        ha='center', va='bottom', fontsize=22, fontweight='bold')
        for i, v in enumerate(n_m):
            if v > 0:
                v = float(Decimal(str(v)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
                ax.text(x[i] + width/2, min(v + n_u[i] + 0.03, 0.97), f'{v:.2f}',
                        ha='center', va='bottom', fontsize=22, fontweight='bold')

    _plot(axes[0], f'Mean Progress Rate', mean_prog_stats)
    _plot(axes[1], f'Max Progress Rate@k', max_prog_stats)
    _plot(axes[2], f'Max AUC@k', max_auc_stats)
    _plot(axes[3], f'Max PPT@k', max_ppt_stats)
    _plot(axes[4], f'Pass@k', pass_stats)

    axes[5].axis('off')

    fig.suptitle(f'Dataset-Level Summary ({tag}) {difficulty if difficulty else "full"}-split', fontsize=42, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_png = os.path.join(plots_dir, f'dataset_level_summary_{difficulty if difficulty else "full"}_split.png')
    out_pdf = os.path.join(plots_dir, f'dataset_level_summary_{difficulty if difficulty else "full"}_split.pdf')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    if save_pdf:
        plt.savefig(out_pdf, dpi=300, bbox_inches='tight')
    return fig