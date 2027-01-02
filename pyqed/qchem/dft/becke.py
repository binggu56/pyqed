"""Compiled reverse product contraction for Becke partition derivatives."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def weight_response(coords, atoms, owners, weights, values, contracted):
    """Exact three-stage Becke (JCP 88, 2547, 1988) product pullback.

    Adaptation without atom-size corrections, matching the grid's clipping
    and coincident-center conventions. No fast-math or response terms omitted.
    DOI: 10.1063/1.454033. Owned-point motion is included. With contracted=True,
    accumulate the values-weighted response without storing a grid-sized tensor.
    """
    natom, npoint = len(atoms), len(coords)
    output = np.zeros((natom, 1 if contracted else npoint, 3))
    npair = natom*(natom-1)//2
    pairs = np.empty((npair, 2), dtype=np.int64)
    distances = np.empty(npair)
    directions = np.empty((npair, 3))
    count = 0
    for a in range(natom):
        for b in range(a+1, natom):
            delta = atoms[a]-atoms[b]
            distance = np.sqrt(delta[0]**2 + delta[1]**2 + delta[2]**2)
            if distance < 1e-14:
                continue
            pairs[count, 0], pairs[count, 1] = a, b
            distances[count] = distance
            directions[count] = delta/distance
            count += 1
    dist = np.empty(natom)
    unit = np.empty((natom, 3))
    product = np.empty(natom)
    bar = np.empty(natom)
    tape = np.empty((count, 5))
    for point in range(npoint):
        owner = owners[point]
        for a in range(natom):
            squared = 0.
            for axis in range(3):
                delta_axis = coords[point, axis] - atoms[a, axis]
                unit[a, axis] = delta_axis
                squared += delta_axis * delta_axis
            dist[a] = np.sqrt(squared)
            for axis in range(3):
                unit[a, axis] = unit[a, axis]/dist[a] if dist[a] > 1e-14 else 0.
            product[a] = 1.
        for pair in range(count):
            a, b = pairs[pair]
            mu = (dist[a]-dist[b])/distances[pair]
            g = min(1., max(-1., mu))
            gp = 1. if abs(mu) <= 1. else 0.
            for stage in range(3):
                gp *= 1.5*(1.-g*g)
                g = .5*g*(3.-g*g)
            switch = .5*(1.-g)
            tape[pair, 0], tape[pair, 1], tape[pair, 2] = mu, switch, gp
            tape[pair, 3], tape[pair, 4] = product[a], product[b]
            product[a] *= switch
            product[b] *= 1.-switch
        denominator = product.sum()
        if denominator == 0.:
            denominator = 1.
        weight = weights[point]*(values[point] if contracted else 1.)
        for a in range(natom):
            bar[a] = -weight*product[owner]/(denominator*denominator)
        bar[owner] += weight/denominator
        index = 0 if contracted else point
        for pair in range(count-1, -1, -1):
            a, b = pairs[pair]
            mu, switch, gp, pa, pb = tape[pair]
            factor = -.5*gp*(bar[a]*pa-bar[b]*pb)/distances[pair]
            for axis in range(3):
                output[a, index, axis] -= factor*(unit[a, axis]+mu*directions[pair, axis])
                output[b, index, axis] += factor*(unit[b, axis]+mu*directions[pair, axis])
                output[owner, index, axis] += factor*(unit[a, axis]-unit[b, axis])
            bar[a] *= switch
            bar[b] *= 1.-switch
    return output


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
