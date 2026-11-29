"""Fixed-capacity replay buffer shared by every member of the population.

This buffer is the bridge in Evolutionary Reinforcement Learning: the genetic
algorithm never uses per-step data, yet its rollouts generate a great deal of
it.  Storing those transitions and letting a gradient learner consume them is
what turns an otherwise sample-hungry evolutionary search into something that
can run on a laptop.
"""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """Circular buffer of ``(state, action, reward, next_state, done)`` tuples."""

    def __init__(self, capacity: int, observation_size: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if observation_size <= 0:
            raise ValueError("observation_size must be positive")
        self.capacity = int(capacity)
        self.observation_size = int(observation_size)
        self.states = np.zeros((self.capacity, self.observation_size), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.observation_size), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self._cursor = 0
        self._size = 0
        self._total_added = 0

    def __len__(self) -> int:
        return self._size

    @property
    def total_added(self) -> int:
        """Transitions written since construction, including overwritten ones."""
        return self._total_added

    def add_batch(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
    ) -> int:
        """Append a batch of transitions, wrapping around when full."""
        states = np.atleast_2d(np.asarray(states, dtype=np.float32))
        next_states = np.atleast_2d(np.asarray(next_states, dtype=np.float32))
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
        dones = np.asarray(dones, dtype=np.float32).reshape(-1)
        count = states.shape[0]
        if not (next_states.shape[0] == actions.size == rewards.size == dones.size == count):
            raise ValueError("All transition components must share the same length")
        if count == 0:
            return 0
        if states.shape[1] != self.observation_size:
            raise ValueError(
                f"Expected observations of size {self.observation_size}, received {states.shape[1]}"
            )
        if count >= self.capacity:
            # Only the most recent ``capacity`` transitions can be kept.
            states, actions = states[-self.capacity :], actions[-self.capacity :]
            rewards, dones = rewards[-self.capacity :], dones[-self.capacity :]
            next_states = next_states[-self.capacity :]
            count = self.capacity
        end = self._cursor + count
        if end <= self.capacity:
            indices = slice(self._cursor, end)
            self.states[indices] = states
            self.next_states[indices] = next_states
            self.actions[indices] = actions
            self.rewards[indices] = rewards
            self.dones[indices] = dones
        else:
            first = self.capacity - self._cursor
            self.states[self._cursor :] = states[:first]
            self.next_states[self._cursor :] = next_states[:first]
            self.actions[self._cursor :] = actions[:first]
            self.rewards[self._cursor :] = rewards[:first]
            self.dones[self._cursor :] = dones[:first]
            remainder = count - first
            self.states[:remainder] = states[first:]
            self.next_states[:remainder] = next_states[first:]
            self.actions[:remainder] = actions[first:]
            self.rewards[:remainder] = rewards[first:]
            self.dones[:remainder] = dones[first:]
        self._cursor = end % self.capacity
        self._size = min(self.capacity, self._size + count)
        self._total_added += count
        return count

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
        """Draw a uniform random minibatch with replacement."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self._size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        indices = rng.integers(0, self._size, size=batch_size)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )

    def clear(self) -> None:
        self._cursor = 0
        self._size = 0
