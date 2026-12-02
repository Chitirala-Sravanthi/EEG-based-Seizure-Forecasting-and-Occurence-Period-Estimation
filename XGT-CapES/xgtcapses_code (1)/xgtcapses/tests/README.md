CPU-only checks that do not need PyTorch or EEG data:

    python tests/test_data.py .      # catalogue, timelines, labels, folds, leakage check, cache
    python tests/test_metrics.py .   # metrics, EMA/hysteresis alarms, event scoring, statistics
    python tests/test_report.py .    # full report on synthetic prediction files

The PyTorch parts are exercised end-to-end by `python -m xgtcapses.run --stage smoke`.
