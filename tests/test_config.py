from firstsignal import config


def test_splits_do_not_overlap():
    dev, test, holdout = (
        set(config.DEV_CUTOFFS),
        set(config.TEST_CUTOFFS),
        set(config.HOLDOUT_CUTOFFS),
    )
    assert not dev & test and not dev & holdout and not test & holdout


def test_dev_outcomes_are_known_before_test_begins():
    gap = min(config.TEST_CUTOFFS) - max(config.DEV_CUTOFFS)
    assert gap.days >= config.LOOKAHEAD_DAYS
