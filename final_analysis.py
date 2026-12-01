"""Generate final-report figures and supplementary diagnostics.

Run from any directory: python final_analysis.py
When installed in the team repository, prefer its existing data/ and
outputs/ artifacts; otherwise use the bundled, audited small snapshots.

Authors: Rodrigo Li and Larry Zhang
Course: CSE 163, Autumn 2026
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from final_stats import (player_table, stage_effect, stage_leave_one_out,
                         trend_analysis,
                         validate_full_matches, validate_seasons)

plt.switch_backend('Agg')

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / 'final_figures'
OUTPUTS = ROOT / 'final_outputs'
BLUE = '#17345B'
TEAL = '#087F83'
GOLD = '#DC9C3D'
GRAY = '#7C8795'
BG = '#F8FAFC'


def first_existing(*paths: str) -> Path:
    """Select the first existing supported source path; fail transparently."""
    for relative in paths:
        result = ROOT / relative
        if result.is_file():
            return result
    raise FileNotFoundError('No source found among: ' + ', '.join(paths))


def set_axes(ax: Any, title: str, ylabel: str = '') -> None:
    """Apply a restrained, consistent figure design."""
    ax.set_title(title, fontsize=16, loc='left', weight='bold', pad=13)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#DCE3EA', alpha=.75)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', labelsize=15)


def export(name: str) -> None:
    """Write the currently active figure with reproducible rendering."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=1.4)
    plt.savefig(FIGURES / name, dpi=205, facecolor='white',
                bbox_inches='tight')
    plt.close()


def plot_players(players: pd.DataFrame) -> None:
    """Show observed career counts and rates only where available."""
    frame = player_table(players)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(frame))
    ax.barh(y, frame['goals'], color=BLUE, label='Goals')
    ax.barh(y, frame['assists'], left=frame['goals'], color=GOLD,
            label='Assists')
    ax.set_yticks(y, frame['player'])
    ax.invert_yaxis()
    set_axes(ax, 'Career contributions in the UEFA snapshot',
             'Goals plus assists')
    ax.set_ylabel('')
    ax.set_xlabel('UEFA-listed career events', fontsize=15)
    ax.legend(frameon=False, loc='lower right')
    for i, number in enumerate(frame['contributions']):
        ax.text(number + 2, i, str(int(number)), va='center', fontsize=15)
    ax.set_xlim(0, max(frame['contributions']) + 29)
    ax.set_xticks([0, 50, 100, 150, 200])
    export('01_career_contributions.png')

    known = frame.dropna(subset=['appearances']).copy()
    known = known.sort_values('contributions_per_appearance')
    fig, ax = plt.subplots(figsize=(9, 4.0))
    y = np.arange(len(known))
    width = .33
    ax.barh(y - width / 2, known['goals_per_appearance'], width,
            color=TEAL, label='Goals')
    ax.barh(y + width / 2,
            known['contributions_per_appearance'], width,
            color=GOLD, label='Goals + assists')
    ax.set_yticks(y, known['player'])
    ax.set_xlabel('Events per listed appearance', fontsize=15)
    set_axes(ax, 'Goals and contributions per listed appearance')
    ax.set_ylim(-1.3, len(known) - .5)
    ax.legend(loc='lower center', ncol=2, frameon=False)
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, .25, .5, .75, 1.0])
    export('02_appearance_rates.png')


def plot_peaks(peaks: pd.DataFrame) -> None:
    """Plot selected audited peak records without implying complete seasons."""
    chosen = peaks.sort_values(['goals', 'player']).copy()
    chosen['label'] = chosen['player'].str.split().str[-1] + ' | ' + \
        chosen['season']
    fig, (ax, timeline) = plt.subplots(1, 2, figsize=(9, 4.9),
                                       width_ratios=[1.05, 1])
    y = np.arange(len(chosen))
    colors = [BLUE if n == 'Cristiano Ronaldo' else GRAY
              for n in chosen['player']]
    ax.barh(y, chosen['goals'], color=colors)
    ax.set_yticks(y, chosen['label'])
    ax.set_xlim(0, 20)
    ax.set_xlabel('Goals in selected season')
    set_axes(ax, 'Selected seasons')
    for i, value in enumerate(chosen['goals']):
        ax.text(value + .2, i, str(int(value)), va='center', fontsize=15)

    ronaldo = chosen.loc[chosen['player'] == 'Cristiano Ronaldo']
    years = ronaldo['season'].str[:4].astype(int)
    timeline.scatter(years, ronaldo['goals'], s=58, color=BLUE)
    for year, goals in zip(years, ronaldo['goals']):
        timeline.annotate(str(goals), (year, goals), xytext=(0, 8),
                          textcoords='offset points', ha='center')
    timeline.set_xticks(range(years.min(), years.max() + 1, 3))
    timeline.tick_params(axis='x', rotation=35)
    timeline.set_xlim(years.min() - 1, years.max() + 1)
    timeline.set_ylim(0, 20)
    timeline.set_yticks([0, 5, 10, 15, 20])
    ax.set_xticks([0, 5, 10, 15, 20])
    timeline.set_xlabel('Season starting year')
    set_axes(timeline, 'Ronaldo by year', 'Goals')
    export('03_selected_peak_seasons.png')


def plot_seasons(seasons: pd.DataFrame, slope: float) -> None:
    """Plot observed goals-per-match means with a descriptive linear fit."""
    seasons = validate_seasons(seasons)
    x = seasons['season'].str[:4].to_numpy(dtype=int)
    y = seasons['mean_goals'].to_numpy()
    line = y.mean() + slope * (x - x.mean())
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(x, y, color=TEAL, marker='o', markersize=5, linewidth=2.1,
            label='Observed goal rate')
    ax.plot(x, line, '--', color=GOLD, linewidth=1.9,
            label='Exploratory linear trend')
    ax.set_xticks(x[::2])
    ax.set_xlabel('Season starting year')
    ax.set_ylim(2.55, 3.50)
    set_axes(ax, 'Mean goals per match by season',
             'Match goals (season mean)')
    ax.legend(frameon=False, loc='upper left', fontsize=13)
    export('04_season_goal_trend.png')


def plot_stage(stats: dict[str, float]) -> None:
    """Plot observed high-scoring proportions for both competition stages."""
    fig, ax = plt.subplots(figsize=(9, 3.9))
    vals = [stats['group_rate'] * 100, stats['knockout_rate'] * 100]
    bars = ax.bar(['Group stage', 'Knockout stage'], vals,
                  color=[BLUE, TEAL], width=.47)
    for rect, value in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, value + .7,
                f'{value:.1f}%', ha='center', fontsize=15, weight='bold')
    ax.set_ylim(0, 70)
    set_axes(ax, 'Matches with three or more goals',
             'Share of games (%)')
    export('05_stage_goal_frequency.png')


def plot_model(model: dict[str, Any]) -> None:
    """Make discrimination and baseline comparisons visually explicit."""
    names = ['Accuracy', 'F1', 'ROC-AUC']
    fitted = [model['test_accuracy'], model['test_f1'], model['test_roc_auc']]
    baseline = [model['baseline_accuracy'], model['baseline_f1'], .5]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4))
    w = .32
    ax.bar(x - w / 2, fitted, w, color=BLUE,
           label=model.get('model_label', 'Selected model'))
    ax.bar(x + w / 2, baseline, w, color=GOLD, label='Majority baseline')
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    set_axes(ax, 'Performance on the two held-out seasons', 'Score')
    ax.legend(frameon=False, loc='upper right')
    for bars in ax.containers:
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=15)
    export('06_model_baseline.png')


def load_stage_metrics() -> dict[str, Any]:
    """Prefer regenerated repository metrics over the bundled snapshot."""
    original = [ROOT / 'outputs/eda_metrics.json',
                ROOT / 'eda_metrics.json']
    for path in original:
        if path.is_file():
            source = json.loads(path.read_text(encoding='utf-8'))
            stage = source['stage_summary']
            return {
                'group': {'n': stage['Group']['n'],
                          'three_plus': stage['Group']['high_scoring']},
                'knockout': {'n': stage['Knockout']['n'],
                             'three_plus': stage['Knockout']['high_scoring']},
                'season_cluster_bootstrap_95': [
                    source['season_bootstrap']['ci_low'],
                    source['season_bootstrap']['ci_high']],
                'iid_bootstrap_95': [source['bootstrap']['ci_low'],
                                     source['bootstrap']['ci_high']],
                'cramers_v': source['chi_square']['cramers_v'],
                'chi_square': source['chi_square']['chi2'],
                'chi_square_p': source['chi_square']['p']}
    path = first_existing('supporting_data/stage_summary.json')
    return json.loads(path.read_text(encoding='utf-8'))


def load_model_metrics() -> dict[str, Any]:
    """Normalize the existing full team JSON or its exact small snapshot."""
    original = [ROOT / 'outputs/model_metrics.json',
                ROOT / 'model_metrics.json']
    for path in original:
        if path.is_file():
            data = json.loads(path.read_text(encoding='utf-8'))
            test = data['test_results']
            return {'model': str(data['selected']),
                    'model_label': {'logistic': 'Logistic regression',
                                    'forest': 'Random forest'}.get(
                        data['selected']['name'], 'Selected model'),
                    'train': data['sample_sizes']['train'],
                    'validation': data['sample_sizes']['validation'],
                    'test': data['sample_sizes']['test'],
                    **{k: test[k] for k in (
                        'tn', 'fp', 'fn', 'tp', 'specificity',
                        'predicted_high', 'predicted_lower',
                        'predicted_high_share') if k in test},
                    'test_accuracy': test['accuracy'],
                    'test_precision': test['precision'],
                    'test_recall': test['recall'],
                    'test_f1': test['f1'],
                    'test_roc_auc': test['roc_auc'],
                    'baseline_accuracy': test['baseline_majority_accuracy'],
                    'baseline_f1': test['baseline_majority_f1']}
    path = first_existing('supporting_data/model_metrics.json')
    return json.loads(path.read_text(encoding='utf-8'))


def create_all() -> dict[str, Any]:
    """Run checks, save figures and write a machine-readable results file."""
    plt.rcParams.update({'font.size': 15, 'axes.labelsize': 15,
                         'legend.fontsize': 14})
    seasons = pd.read_csv(first_existing('outputs/season_summary.csv',
                                         'season_summary.csv',
                                         'supporting_data/season_summary.csv'))
    players = pd.read_csv(first_existing(
        'data/players_uefa_2026_11_12.csv',
        'players_uefa_2026_11_12.csv',
        'supporting_data/players_uefa_2026_11_12.csv'))
    peaks = pd.read_csv(first_existing(
        'data/verified_peak_seasons.csv',
        'verified_peak_seasons.csv',
        'supporting_data/verified_peak_seasons.csv'))
    stage = load_stage_metrics()
    model = load_model_metrics()
    cleaned = validate_seasons(seasons)
    fixture_paths = [ROOT / 'data/matches_2011_2024.csv',
                     ROOT / 'matches_2011_2024.csv']
    raw_present = False
    stage_sensitivity = {}
    for path in fixture_paths:
        if path.exists():
            matches = pd.read_csv(path)
            validate_full_matches(matches, cleaned)
            stage_sensitivity = stage_leave_one_out(matches)
            raw_present = True
            break
    stage_stats = stage_effect(stage)
    trend = trend_analysis(cleaned)
    plot_players(players)
    plot_peaks(peaks)
    plot_seasons(cleaned, trend['slope_goals_per_game_per_season'])
    plot_stage(stage_stats)
    plot_model(model)
    report = {'fixture_level_reconciled': raw_present,
              'data_source': 'project repository or exact small snapshots',
              'stage': {**stage_stats, **stage,
                        'leave_one_season_out': stage_sensitivity},
              'trend': trend,
              'model': model,
              'players': player_table(players).replace(
                  {np.nan: None}).to_dict(orient='records')}
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / 'final_results.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding='utf-8')
    print(json.dumps({'fixture_level_reconciled': raw_present,
                      'stage': stage_stats, 'trend': trend}, indent=2))
    return report


def main() -> None:
    """Regenerate the six report figures and audited numerical results."""
    create_all()


if __name__ == '__main__':
    main()
