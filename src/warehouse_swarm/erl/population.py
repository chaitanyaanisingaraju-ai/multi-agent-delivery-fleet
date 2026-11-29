"""Genetic operators over flat policy genomes.

This is the "evolution" half of ERL.  Individuals are the flat parameter vectors
of :class:`~warehouse_swarm.erl.policy.QNetwork`, so selection, crossover and
mutation are plain array operations and the same genome can be handed to the
gradient learner without conversion.

The operator set follows Khadka and Tumer: elitism preserves the best policies
untouched, tournament selection fills the rest, crossover mixes two parents, and
mutation perturbs a random subset of weights.  Occasional "super" mutations and
weight resets keep the population from collapsing onto one behaviour, which is
the usual failure mode when fitness is noisy -- and multi-robot fitness is very
noisy, because one unlucky traffic jam can cost a good policy an episode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class EvolutionConfig:
    """Hyper-parameters for the genetic algorithm."""

    population_size: int = 16
    elite_count: int = 3
    tournament_size: int = 3
    crossover_rate: float = 0.8
    mutation_rate: float = 0.9
    mutation_fraction: float = 0.06
    mutation_strength: float = 0.08
    super_mutation_probability: float = 0.05
    super_mutation_strength: float = 1.0
    reset_probability: float = 0.02
    weight_clip: float = 10.0

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if not 0 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be smaller than population_size")
        if self.tournament_size < 2:
            raise ValueError("tournament_size must be at least 2")


def tournament_select(fitnesses: np.ndarray, config: EvolutionConfig, rng: np.random.Generator) -> int:
    """Return the index of the fittest of ``tournament_size`` random candidates."""
    size = min(config.tournament_size, fitnesses.size)
    candidates = rng.choice(fitnesses.size, size=size, replace=False)
    return int(candidates[int(np.argmax(fitnesses[candidates]))])


def crossover(first: np.ndarray, second: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform crossover: each gene is taken from either parent with equal odds."""
    if first.shape != second.shape:
        raise ValueError("Parents must have the same genome length")
    mask = rng.random(first.shape[0]) < 0.5
    return np.where(mask, first, second).astype(np.float32)


def mutate(genome: np.ndarray, config: EvolutionConfig, rng: np.random.Generator) -> np.ndarray:
    """Return a mutated copy of ``genome``.

    A random ``mutation_fraction`` of genes receive Gaussian noise scaled to
    their own magnitude, so large and small weights are perturbed proportionally.
    A small share of those genes instead receive a much larger kick or are
    resampled outright, which lets the search escape a local optimum without
    destroying the rest of the network.
    """
    mutated = genome.astype(np.float32, copy=True)
    count = max(1, int(round(config.mutation_fraction * mutated.size)))
    indices = rng.choice(mutated.size, size=count, replace=False)
    magnitudes = np.abs(mutated[indices]) + 1e-3
    noise = rng.normal(0.0, config.mutation_strength * magnitudes).astype(np.float32)

    draws = rng.random(count)
    super_mask = draws < config.super_mutation_probability
    if np.any(super_mask):
        noise[super_mask] = rng.normal(
            0.0, config.super_mutation_strength * magnitudes[super_mask]
        ).astype(np.float32)
    mutated[indices] += noise

    reset_mask = draws >= 1.0 - config.reset_probability
    if np.any(reset_mask):
        mutated[indices[reset_mask]] = rng.normal(0.0, 0.5, size=int(reset_mask.sum())).astype(np.float32)

    if config.weight_clip > 0:
        np.clip(mutated, -config.weight_clip, config.weight_clip, out=mutated)
    return mutated


def evolve_population(
    population: list[np.ndarray],
    fitnesses: np.ndarray,
    config: EvolutionConfig,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[int]]:
    """Produce the next generation and report which parents were kept as elites.

    Returns the new population and the indices (into the *old* population) of the
    elites, so callers can report or checkpoint the surviving champions.
    """
    if len(population) != fitnesses.size:
        raise ValueError("population and fitnesses must have matching lengths")
    order = np.argsort(fitnesses)[::-1]
    elite_indices = [int(index) for index in order[: config.elite_count]]
    children: list[np.ndarray] = [population[index].astype(np.float32, copy=True) for index in elite_indices]

    while len(children) < config.population_size:
        first_parent = population[tournament_select(fitnesses, config, rng)]
        if rng.random() < config.crossover_rate:
            second_parent = population[tournament_select(fitnesses, config, rng)]
            child = crossover(first_parent, second_parent, rng)
        else:
            child = first_parent.astype(np.float32, copy=True)
        if rng.random() < config.mutation_rate:
            child = mutate(child, config, rng)
        children.append(child)

    return children[: config.population_size], elite_indices


def initial_population(
    random_genome: Callable[[], np.ndarray],
    config: EvolutionConfig,
    rng: np.random.Generator,
    seed_genome: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Create a starting population, optionally seeded from a known genome.

    ``random_genome`` is normally a freshly initialised network's parameters, so
    the population starts from the architecture's own Xavier scaling rather than
    from arbitrary noise.  Seeding every individual from one genome and mutating
    all but the first is how training resumes from a checkpoint without throwing
    away progress.
    """
    population: list[np.ndarray] = []
    for index in range(config.population_size):
        if seed_genome is not None:
            genome = seed_genome.astype(np.float32, copy=True)
            if index > 0:
                genome = mutate(genome, config, rng)
        else:
            genome = np.asarray(random_genome(), dtype=np.float32)
        population.append(genome)
    return population
