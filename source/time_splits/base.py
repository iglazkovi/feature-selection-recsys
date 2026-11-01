import pandas as pd


class BaseTimeSplit:
    def __init__(self, config) -> None:
        self.config = config

    def split(self, history, step):
        raise NotImplementedError

    def build(self, eval_events, step):
        histories = eval_events.groupby('item', sort=True)['user'].agg(list)
        rows = []
        for item, history in histories.items():
            parts = self.split(history, step)
            if parts is not None and len(parts[1]) > 0:
                rows.append((item, parts[0], parts[1]))
        return pd.DataFrame(rows, columns=['item', 'known', 'target'])
