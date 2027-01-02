"""Compact periodic Becke partitions."""

import numpy as np
from numba import njit


@njit(cache=True)
def periodic_partition(coords, sites, species, neighbors, radius):
    """Sum translation-covariant compact Becke products over periodic centers.

    Each center uses the same translated neighbor environment. A smooth radial
    switch gives exact compact support so the periodic normalization includes
    every contributing image. Adaptation of Becke (1988), not its molecular
    partition: radial support and finite neighbor shells are numerical choices.
    """
    inverse = np.zeros((neighbors.shape[0], neighbors.shape[1]))
    for species_index in range(len(neighbors)):
        for j in range(len(neighbors[species_index])):
            v = neighbors[species_index, j]
            length = np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
            if length > 1e-14:
                inverse[species_index, j] = 1 / length
    total = np.zeros(len(coords))
    for point in range(len(coords)):
        for index in range(len(sites)):
            x = coords[point, 0] - sites[index, 0]
            y = coords[point, 1] - sites[index, 1]
            z = coords[point, 2] - sites[index, 2]
            distance = np.sqrt(x * x + y * y + z * z)
            if distance >= radius:
                continue
            g = 2 * distance / radius - 1
            for stage in range(3):
                g = 0.5 * g * (3 - g * g)
            weight = 0.5 * (1 - g)
            species_index = species[index]
            for j in range(len(neighbors[species_index])):
                inv = inverse[species_index, j]
                if inv == 0:
                    continue
                neighbor = neighbors[species_index, j]
                dx, dy, dz = x - neighbor[0], y - neighbor[1], z - neighbor[2]
                mu = (distance - np.sqrt(dx * dx + dy * dy + dz * dz)) * inv
                g = min(1.0, max(-1.0, mu))
                for stage in range(3):
                    g = 0.5 * g * (3 - g * g)
                weight *= 0.5 * (1 - g)
                if weight < 1e-30:
                    break
            total[point] += weight
    return total
