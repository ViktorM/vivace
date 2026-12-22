"""log_interval and eval_interval: at which steps they are due. 0 or null switches them off."""

import pytest

from vivace.train.trainer import interval_due


@pytest.mark.parametrize("every, due", [
    (1, [0, 1, 2, 3, 4, 5]),
    (2, [0, 2, 4]),
    (1000, [0]),            # longer than the run
    (0, []),                # off
    (None, []),             # off: `eval_interval: null` in a recipe
])
def test_steps_at_which_an_interval_is_due(every, due):
    assert [step for step in range(6) if interval_due(step, every)] == due
