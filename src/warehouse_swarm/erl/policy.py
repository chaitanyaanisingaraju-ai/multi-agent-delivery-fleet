"""NumPy Q-network shared by the evolutionary population and the DQN learner.

Using one architecture for both halves of ERL is what makes the hybrid work:
the gradient learner's network can be copied straight into the population, and
an evolved individual can be copied straight into the learner.  The network is
small (30 -> 64 -> 64 -> 5 by default), so NumPy is faster here than a deep
learning framework would be, and it keeps the project free of heavyweight
dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


class QNetwork:
    """Multi-layer perceptron producing one action value per action.

    Hidden layers use ``tanh``, which keeps activations bounded and makes
    Gaussian weight mutation behave predictably -- an important property when
    the search operator is mutation rather than gradient descent.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_sizes: Sequence[int] = (64, 64),
        rng: np.random.Generator | None = None,
        parameters: np.ndarray | None = None,
    ) -> None:
        if input_size <= 0 or output_size <= 0:
            raise ValueError("input_size and output_size must be positive")
        if any(size <= 0 for size in hidden_sizes):
            raise ValueError("hidden layer sizes must be positive")
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.hidden_sizes = tuple(int(size) for size in hidden_sizes)
        self.layer_sizes = (self.input_size, *self.hidden_sizes, self.output_size)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        if parameters is not None:
            self.set_flat(parameters)
        else:
            self._initialise(rng or np.random.default_rng())

    # ------------------------------------------------------------- structure

    @property
    def parameter_count(self) -> int:
        """Total number of trainable scalars, i.e. the genome length."""
        return sum(
            fan_in * fan_out + fan_out
            for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:])
        )

    def _initialise(self, rng: np.random.Generator) -> None:
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))  # Xavier uniform, suited to tanh
            self.weights.append(rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32))
            self.biases.append(np.zeros(fan_out, dtype=np.float32))

    # -------------------------------------------------------------- inference

    def forward(self, observations: np.ndarray) -> np.ndarray:
        """Return ``(batch, actions)`` action values for a batch of observations."""
        activation = np.atleast_2d(np.asarray(observations, dtype=np.float32))
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            activation = activation @ weight + bias
            if index < len(self.weights) - 1:
                activation = np.tanh(activation)
        return activation

    def forward_with_cache(self, observations: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Forward pass that also returns each layer input, for backpropagation."""
        activation = np.atleast_2d(np.asarray(observations, dtype=np.float32))
        cache = [activation]
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            activation = activation @ weight + bias
            if index < len(self.weights) - 1:
                activation = np.tanh(activation)
                cache.append(activation)
        return activation, cache

    def act(self, observations: np.ndarray) -> np.ndarray:
        """Greedy action per observation row."""
        return np.argmax(self.forward(observations), axis=1).astype(np.int64)

    def act_epsilon_greedy(
        self, observations: np.ndarray, epsilon: float, rng: np.random.Generator
    ) -> np.ndarray:
        """Greedy actions with uniform exploration at rate ``epsilon``."""
        actions = self.act(observations)
        if epsilon <= 0.0:
            return actions
        explore = rng.random(actions.shape[0]) < epsilon
        if np.any(explore):
            actions[explore] = rng.integers(0, self.output_size, size=int(explore.sum()))
        return actions

    # ------------------------------------------------------------- parameters

    def get_flat(self) -> np.ndarray:
        """Return every parameter as one flat ``float32`` vector (the genome)."""
        chunks: list[np.ndarray] = []
        for weight, bias in zip(self.weights, self.biases):
            chunks.append(weight.reshape(-1))
            chunks.append(bias.reshape(-1))
        return np.concatenate(chunks).astype(np.float32)

    def set_flat(self, parameters: np.ndarray) -> None:
        """Load parameters from a flat vector produced by :meth:`get_flat`."""
        flat = np.asarray(parameters, dtype=np.float32).reshape(-1)
        expected = sum(
            fan_in * fan_out + fan_out
            for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:])
        )
        if flat.size != expected:
            raise ValueError(f"Expected {expected} parameters, received {flat.size}")
        self.weights = []
        self.biases = []
        offset = 0
        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            weight_size = fan_in * fan_out
            self.weights.append(flat[offset : offset + weight_size].reshape(fan_in, fan_out).copy())
            offset += weight_size
            self.biases.append(flat[offset : offset + fan_out].copy())
            offset += fan_out

    def clone(self) -> "QNetwork":
        """Return an independent copy of this network."""
        return QNetwork(
            self.input_size,
            self.output_size,
            self.hidden_sizes,
            parameters=self.get_flat(),
        )

    def soft_update_from(self, other: "QNetwork", tau: float) -> None:
        """Move this network a fraction ``tau`` towards ``other`` (target update)."""
        if not 0.0 < tau <= 1.0:
            raise ValueError("tau must lie in (0, 1]")
        for index in range(len(self.weights)):
            self.weights[index] += tau * (other.weights[index] - self.weights[index])
            self.biases[index] += tau * (other.biases[index] - self.biases[index])

    # ------------------------------------------------------------ persistence

    def save(self, path: str | Path, metadata: dict | None = None) -> Path:
        """Save the network to a ``.npz`` archive."""
        target = Path(path).with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            parameters=self.get_flat(),
            layer_sizes=np.asarray(self.layer_sizes, dtype=np.int64),
            metadata=np.asarray(str(metadata or {}), dtype=object),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "QNetwork":
        """Load a network previously written by :meth:`save`."""
        source = Path(path)
        if source.suffix != ".npz":
            source = source.with_suffix(".npz")
        with np.load(source, allow_pickle=True) as archive:
            layer_sizes = [int(size) for size in archive["layer_sizes"]]
            parameters = archive["parameters"]
        return cls(
            layer_sizes[0],
            layer_sizes[-1],
            tuple(layer_sizes[1:-1]),
            parameters=parameters,
        )
