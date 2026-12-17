"""Neural network racer trained on many maps with students/train_maps.py. Needs only numpy.

9 sensors, speed and recent steering  ->  32 tanh neurons  ->  steering and corner speed

On a straight the car may go faster than the corner speed, as long as it can still
brake before the wall ahead: target^2 = corner^2 + 2 * braking * free distance.
Evolution tunes how much of that it uses and the distance it keeps in reserve.

The network sees every situation twice, as it is and mirrored left to right.
What it learns in a left turn therefore works in a right turn too.
"""
from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np

N_SENSORS = 9
N_INPUTS = 2 * N_SENSORS + 3  # sensors near and far, speed, last steering, average steering
N_HIDDEN = 32
N_OUTPUTS = 2  # steering, corner speed
SHAPES = {"W1": (N_HIDDEN, N_INPUTS), "b1": (N_HIDDEN,), "W2": (N_OUTPUTS, N_HIDDEN), "b2": (N_OUTPUTS,),
          "straight": (2,)}

TILE = 80
MAX_SPEED = 500
TOP_TARGET = 400       # highest corner speed the network can ask for, px/s
STRAIGHT = 2 * 100 * TILE  # 2 * braking in px/s^2, for distances in tiles
SPEED_TOLERANCE = 10    # brake only when this much above the target, px/s
STEER_DEADZONE = 0.1
STEER_MEMORY = 0.95    # how slowly the average steering forgets


class AIbrain_racer:
    def __init__(self) -> None:
        self.NAME = "racer"
        self.score = 0.0

        # Memory of one drive. It is never inherited.
        self.x = self.y = self.speed = 0.0
        self.last_steer = self.average_steer = 0.0
        self.path: list[tuple[int, int]] = []
        self.lap_time: float | None = None

        self.W1 = np.random.normal(0, 0.5, SHAPES["W1"])
        self.b1 = np.random.normal(0, 0.5, SHAPES["b1"])
        self.W2 = np.random.normal(0, 0.5, SHAPES["W2"])
        self.b2 = np.array([0.0, -0.5])
        self.straight = np.array([0.3, 1.0])  # share of the braking distance used, reserve in tiles
        self.sigma = 0.05
        self.store()

    # ---------- driving ----------

    def passcardata(self, x: float, y: float, speed: float) -> None:
        self.x, self.y, self.speed = x, y, speed
        tile = int(y // TILE), int(x // TILE)
        if not self.path:
            self.path.append(tile)
        elif tile != self.path[-1]:
            if len(self.path) > 1 and tile == self.path[-2]:
                self.path.pop()  # driving back does not count
            else:
                self.path.append(tile)

    def decide(self, data: Sequence[float]) -> np.ndarray:
        rays = np.asarray(data, dtype=float)
        steer, pace = self._network(rays, 1)
        mirror_steer, mirror_pace = self._network(rays[::-1], -1)
        steer -= mirror_steer  # positive = left
        pace = np.clip((pace + mirror_pace) / 2, -30, 30)
        corner = TOP_TARGET / (1 + np.exp(-pace))
        gain, margin = self.straight
        target = np.sqrt(corner ** 2 + STRAIGHT * max(0.0, gain) * max(0.0, rays[3:6].max() - margin))

        left, right = steer > STEER_DEADZONE, steer < -STEER_DEADZONE
        self.last_steer = float(left) - float(right)
        self.average_steer = STEER_MEMORY * self.average_steer + (1 - STEER_MEMORY) * self.last_steer
        return np.array([self.speed < target, self.speed > target + SPEED_TOLERANCE, left, right], dtype=float)

    def _network(self, rays: np.ndarray, side: int) -> np.ndarray:
        inputs = np.concatenate([
            2 * rays / (rays + 1) - 1,  # detail near the car
            2 * rays / (rays + 4) - 1,  # detail far ahead
            [4 * self.speed / MAX_SPEED - 1, side * self.last_steer, 2 * side * self.average_steer],
        ])
        hidden = np.tanh((self.W1 @ inputs + self.b1).astype(np.float32))  # as in training
        return self.W2 @ hidden.astype(float) + self.b2

    # ---------- score for training inside the app ----------

    def calculate_score(self, distance: float, time: float, no: int) -> None:
        """Checkpoints first. A finished lap adds 100 points and 5 more for each second under 50 s."""
        if self.lap_time is not None:
            return
        self.score = float(len(self.path) - 1)
        if len(self.path) > 3 and self.path[-1] != self.path[1]:
            (r0, c0), (r, c) = self.path[0], self.path[-1]
            if r == r0 and c == c0 + 1:  # the tile before the start, reached the long way round
                self.lap_time = time
                self.score += 100 + 5 * (50 - time)

    def getscore(self) -> float:
        return self.score

    # ---------- evolution and saving ----------

    def mutate(self) -> None:
        for weights in (self.W1, self.b1, self.W2, self.b2, self.straight):
            weights += np.random.normal(0, self.sigma, weights.shape)
        self.store()

    def store(self) -> None:
        self.parameters = copy.deepcopy({
            "W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
            "straight": self.straight,
            "sigma": self.sigma, "NAME": self.NAME,
        })

    def get_parameters(self) -> dict[str, Any]:
        self.store()
        return copy.deepcopy(self.parameters)

    def set_parameters(self, parameters: Any) -> None:
        loaded = {}
        for key, shape in {**SHAPES, "sigma": ()}.items():
            value = np.array(parameters[key], dtype=float, copy=True)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{key} must hold finite numbers with shape {shape}.")
            loaded[key] = value
        self.W1, self.b1, self.W2, self.b2, self.straight = (loaded[key] for key in SHAPES)
        self.sigma = float(loaded["sigma"])
        self.NAME = str(parameters["NAME"])
        self.store()
