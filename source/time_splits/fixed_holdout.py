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
