"""Map analysis utilities: connected components over a walkability grid."""

from collections import deque

import numpy as np

_DIRS4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIRS8 = (*_DIRS4, (1, 1), (1, -1), (-1, 1), (-1, -1))


def component_labels(walkable: np.ndarray, connectivity: int = 4) -> np.ndarray:
    """Label the connected components of walkable cells.

    Returns an int32 array with the same shape as ``walkable``: blocked cells
    are -1, and each connected component of walkable cells (under the given
    connectivity) gets a unique label 0..n-1 in row-major discovery order.
    """
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    dirs = _DIRS4 if connectivity == 4 else _DIRS8
    labels = np.full(walkable.shape, -1, dtype=np.int32)
    height, width = walkable.shape
    next_label = 0
    for y in range(height):
        for x in range(width):
            if not walkable[y, x] or labels[y, x] != -1:
                continue
            queue = deque([(x, y)])
            labels[y, x] = next_label
            while queue:
                cx, cy = queue.popleft()
                for dx, dy in dirs:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < width and 0 <= ny < height and walkable[ny, nx] and labels[ny, nx] == -1:
                        labels[ny, nx] = next_label
                        queue.append((nx, ny))
            next_label += 1
    return labels


def num_components(walkable: np.ndarray, connectivity: int = 4) -> int:
    """Number of connected components among walkable cells (0 when none)."""
    return int(component_labels(walkable, connectivity).max()) + 1
