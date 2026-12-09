from source.time_splits.base import BaseTimeSplit


class FixedHoldout(BaseTimeSplit):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.holdout_size = config.get('holdout_size', 3)

    def split(self, history, step):
        boundary = max(len(history) - self.holdout_size, 0)
        if step > boundary:
            return None
        return history[:step], history[boundary:]

    def build(self, eval_events, step):
        holdout = super().build(eval_events, step)
        histories = eval_events.groupby('item', sort=False)['user'].agg(list)
        holdout['excluded_users'] = [
            histories[item][:-len(target)]
            for item, target in zip(holdout['item'], holdout['target'])
        ]
        return holdout
