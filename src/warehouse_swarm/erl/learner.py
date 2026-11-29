"""Double DQN gradient learner written directly in NumPy.

This is the "reinforcement learning" half of ERL.  It never runs an episode of
its own: it learns entirely from transitions the evolutionary population
generated, and its network is periodically injected back into that population.
When the injected individual survives selection, gradient information has
reached the evolutionary search; when it does not, the search is unharmed.

Backpropagation is written out by hand because the network is a three-layer
perceptron.  At this size NumPy beats a deep-learning framework on a CPU, and
it removes any dependency on a framework install.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .policy import QNetwork
from .replay import ReplayBuffer


@dataclass
class LearnerConfig:
    """Hyper-parameters for the gradient learner."""

    learning_rate: float = 1e-3
    discount: float = 0.98
    batch_size: int = 256
    updates_per_generation: int = 200
    target_update_tau: float = 0.02
    huber_delta: float = 5.0
    gradient_clip: float = 5.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    exploration_start: float = 0.35
    exploration_end: float = 0.05
    exploration_decay_generations: int = 80

    def exploration(self, generation: int) -> float:
        """Linear epsilon schedule used when the learner's actor collects data."""
        if self.exploration_decay_generations <= 0:
            return self.exploration_end
        fraction = min(1.0, max(0.0, generation / self.exploration_decay_generations))
        return float(self.exploration_start + fraction * (self.exploration_end - self.exploration_start))


class _Adam:
    """Adam optimiser state for a list of parameter tensors."""

    def __init__(self, shapes: list[tuple[int, ...]], config: LearnerConfig) -> None:
        self.config = config
        self.first_moment = [np.zeros(shape, dtype=np.float32) for shape in shapes]
        self.second_moment = [np.zeros(shape, dtype=np.float32) for shape in shapes]
        self.step_count = 0

    def step(self, parameters: list[np.ndarray], gradients: list[np.ndarray]) -> None:
        config = self.config
        self.step_count += 1
        bias_correction1 = 1.0 - config.adam_beta1**self.step_count
        bias_correction2 = 1.0 - config.adam_beta2**self.step_count
        for index, gradient in enumerate(gradients):
            self.first_moment[index] *= config.adam_beta1
            self.first_moment[index] += (1.0 - config.adam_beta1) * gradient
            self.second_moment[index] *= config.adam_beta2
            self.second_moment[index] += (1.0 - config.adam_beta2) * np.square(gradient)
            corrected_first = self.first_moment[index] / bias_correction1
            corrected_second = self.second_moment[index] / bias_correction2
            parameters[index] -= config.learning_rate * corrected_first / (
                np.sqrt(corrected_second) + config.adam_epsilon
            )


class DoubleDQNLearner:
    """Off-policy learner that improves a :class:`QNetwork` from a replay buffer."""

    def __init__(
        self,
        network: QNetwork,
        buffer: ReplayBuffer,
        config: LearnerConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.network = network
        self.target_network = network.clone()
        self.buffer = buffer
        self.config = config or LearnerConfig()
        self.rng = rng or np.random.default_rng()
        shapes = [weight.shape for weight in network.weights] + [bias.shape for bias in network.biases]
        self._optimiser = _Adam(shapes, self.config)
        self.total_updates = 0
        self.last_loss = float("nan")
        self.last_mean_q = float("nan")

    # ------------------------------------------------------------- training

    def train(self, updates: int | None = None) -> float:
        """Run gradient updates and return the mean loss over them."""
        count = self.config.updates_per_generation if updates is None else int(updates)
        if count <= 0:
            return float("nan")
        if len(self.buffer) < self.config.batch_size:
            return float("nan")
        losses = []
        for _ in range(count):
            losses.append(self._update())
            self.target_network.soft_update_from(self.network, self.config.target_update_tau)
        self.total_updates += count
        self.last_loss = float(np.mean(losses))
        return self.last_loss

    def _update(self) -> float:
        config = self.config
        states, actions, rewards, next_states, dones = self.buffer.sample(config.batch_size, self.rng)

        # Double DQN: the online network picks the next action, the target
        # network scores it.  This removes the maximisation bias that a plain
        # DQN target introduces, which matters here because evolutionary
        # rollouts fill the buffer with a wide spread of behaviour.
        next_online = self.network.forward(next_states)
        best_next = np.argmax(next_online, axis=1)
        next_target = self.target_network.forward(next_states)
        bootstrap = next_target[np.arange(next_target.shape[0]), best_next]
        targets = rewards + config.discount * (1.0 - dones) * bootstrap

        predictions, cache = self.network.forward_with_cache(states)
        rows = np.arange(predictions.shape[0])
        selected = predictions[rows, actions]
        self.last_mean_q = float(selected.mean())
        error = selected - targets

        # Huber gradient: linear beyond the delta band so a few wild targets
        # cannot dominate an update.
        gradient_scale = np.clip(error, -config.huber_delta, config.huber_delta)
        output_gradient = np.zeros_like(predictions)
        output_gradient[rows, actions] = gradient_scale

        weight_gradients, bias_gradients = self._backpropagate(cache, output_gradient)
        self._clip(weight_gradients + bias_gradients, config.gradient_clip)
        self._optimiser.step(self.network.weights + self.network.biases, weight_gradients + bias_gradients)

        squared = np.minimum(np.abs(error), config.huber_delta)
        loss = float(np.mean(0.5 * squared**2 + config.huber_delta * np.maximum(0.0, np.abs(error) - squared)))
        return loss

    def _backpropagate(
        self, cache: list[np.ndarray], output_gradient: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return weight and bias gradients for the cached forward pass."""
        batch_size = output_gradient.shape[0]
        layer_count = len(self.network.weights)
        weight_gradients: list[np.ndarray] = [None] * layer_count  # type: ignore[list-item]
        bias_gradients: list[np.ndarray] = [None] * layer_count  # type: ignore[list-item]
        delta = output_gradient
        for index in range(layer_count - 1, -1, -1):
            layer_input = cache[index]
            weight_gradients[index] = (layer_input.T @ delta) / batch_size
            bias_gradients[index] = delta.sum(axis=0) / batch_size
            if index > 0:
                # tanh'(z) = 1 - tanh(z)^2, and cache[index] already holds tanh(z).
                delta = (delta @ self.network.weights[index].T) * (1.0 - np.square(layer_input))
        return weight_gradients, bias_gradients

    @staticmethod
    def _clip(gradients: list[np.ndarray], max_norm: float) -> None:
        if max_norm <= 0:
            return
        total = np.sqrt(sum(float(np.sum(np.square(gradient))) for gradient in gradients))
        if total > max_norm and total > 0:
            scale = max_norm / total
            for gradient in gradients:
                gradient *= scale

    # -------------------------------------------------------------- transfer

    def actor_parameters(self) -> np.ndarray:
        """Flat genome of the learner's current network, ready for injection."""
        return self.network.get_flat()

    def absorb(self, parameters: np.ndarray) -> None:
        """Adopt an evolved genome, e.g. when an elite outperforms the learner."""
        self.network.set_flat(parameters)
        self.target_network.set_flat(parameters)

    def statistics(self) -> dict[str, float]:
        return {
            "learner_loss": self.last_loss,
            "learner_mean_q": self.last_mean_q,
            "learner_updates": float(self.total_updates),
            "buffer_size": float(len(self.buffer)),
        }
