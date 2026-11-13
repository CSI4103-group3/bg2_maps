"""Unit tests for gridpath.analysis (connected components)."""

import numpy as np
import pytest

from gridpath.analysis import component_labels, num_components


def test_single_cell_one_component() -> None:
    w = np.zeros((3, 3), dtype=bool)
    w[1, 1] = True
    assert num_components(w, 4) == 1
    assert (component_labels(w, 4) == -1).sum() == 8


def test_diagonal_cells_connectivity_dependent() -> None:
    w = np.zeros((2, 2), dtype=bool)
    w[0, 0] = True
    w[1, 1] = True
    assert num_components(w, 4) == 2
    assert num_components(w, 8) == 1


def test_l_shape_single_component() -> None:
    w = np.zeros((3, 3), dtype=bool)
    w[0, 0] = True
    w[1, 0] = True
    w[1, 1] = True
    labels = component_labels(w, 4)
    assert num_components(w, 4) == 1
    assert labels[0, 0] == labels[1, 1]


def test_two_separate_blobs() -> None:
    w = np.zeros((4, 6), dtype=bool)
    w[0, 0] = True
    w[1, 0] = True
    w[3, 5] = True
    labels = component_labels(w, 4)
    assert num_components(w, 4) == 2
    assert labels[0, 0] != labels[3, 5]


def test_empty_grid_zero_components() -> None:
    w = np.zeros((3, 3), dtype=bool)
    assert num_components(w, 4) == 0
    assert (component_labels(w, 8) == -1).all()


def test_invalid_connectivity() -> None:
    w = np.zeros((2, 2), dtype=bool)
    with pytest.raises(ValueError, match=r"connectivity must be 4 or 8"):
        _ = component_labels(w, 6)
