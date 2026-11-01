import random

from source.helpers.sampler import random_grid


def test_random_grid_is_deterministic_with_seed():
    params = {"alpha": [0.1, 0.2], "rank": [10, 20, 30]}

    random.seed(2024)
    first_grid, first_names = random_grid(params, n=4)
    random.seed(2024)
    second_grid, second_names = random_grid(params, n=4)

    assert first_names == ("alpha", "rank")
    assert first_names == second_names
    assert first_grid == second_grid
    assert len(first_grid) == 4
