import json
import os

import pandas as pd


def diagnostic_columns(diagnostics):
    return {f'fs_{key}': value for key, value in sorted((diagnostics or {}).items()) if key != 'history'}


class SelectionDiagnostics:
    def __init__(self):
        self.records = {}

    def record(self, window, stage, selection, config, diagnostics):
        if diagnostics is None:
            return
        encoded = json.dumps(config, sort_keys=True)
        key = (window, stage, selection, encoded)
        if key in self.records:
            return
        labels = {
            'window': window,
            'stage': stage,
            'fit_data': 'train' if stage == 'validation' else 'trainval',
            'selection': selection,
            'percentile': config.get('percentage_fs'),
            'selection_config': encoded,
        }
        summary = {key: value for key, value in sorted(diagnostics.items()) if key != 'history'}
        self.records[key] = (labels, summary, diagnostics.get('history', []))
        if 'train_sse' in summary:
            print(f"  {selection} {stage} rank={config.get('rank_fs', config.get('cp_rank_fs'))}: "
                  f"{summary.get('stop_reason')}, iterations={summary.get('n_iter')}, "
                  f"train_sse={summary.get('train_sse')}, relative_sse={summary.get('relative_train_sse')}")
        else:
            print(f"  {selection} {stage}: {summary.get('stop_reason')}, "
                  f"embedding_rank={summary.get('effective_embedding_rank')}, "
                  f"features={summary.get('n_selected')}, backend={summary.get('backend')}")

    def save(self, directory):
        if not self.records:
            return
        summaries, iterations = [], []
        for labels, summary, history in self.records.values():
            summaries.append({**labels, **summary})
            iterations.extend({**labels, **row} for row in history)
        pd.DataFrame(summaries).to_csv(os.path.join(directory, 'selection_diagnostics.csv'), index=False)
        columns = [*next(iter(self.records.values()))[0], 'iteration', 'train_sse', 'train_objective',
                   'relative_train_sse', 'sse_decrease', 'coefficient_change', 'proposed_swaps']
        columns += sorted({key for row in iterations for key in row} - set(columns))
        pd.DataFrame(iterations, columns=columns).to_csv(os.path.join(directory, 'selection_iterations.csv'), index=False)
