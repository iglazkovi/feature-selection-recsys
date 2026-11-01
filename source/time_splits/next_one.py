from source.time_splits.base import BaseTimeSplit


class NextOne(BaseTimeSplit):
    def split(self, history, step):
        if step >= len(history):
            return None
        return history[:step], history[step:step + 1]
