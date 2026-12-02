"""Wall-clock budget for Kaggle commits.

Set the environment variable XGT_DEADLINE (Unix time in seconds) and every stage
stops *before* starting work that would not finish in time.  No checkpoint is
written for an interrupted training run, so the next commit simply retrains it.
"""
import os
import time


def time_left() -> float:
    d = os.environ.get("XGT_DEADLINE")
    return float("inf") if not d else float(d) - time.time()


def enough_time(need_sec: float, what: str = "") -> bool:
    left = time_left()
    if left < need_sec:
        print(f"TIME BUDGET: {left / 60:.0f} min left, need ~{need_sec / 60:.0f} min for {what}; "
              f"stopping here. Re-run the notebook (with this output attached) to continue.")
        return False
    return True
