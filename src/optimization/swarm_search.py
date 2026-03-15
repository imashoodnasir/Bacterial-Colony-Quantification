from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Callable, Dict, List


@dataclass
class Particle:
    position: Dict[str, float]
    velocity: Dict[str, float]
    best_position: Dict[str, float]
    best_score: float


class PSOSearch:
    def __init__(self, search_space: Dict[str, List[float]], n_particles: int, w: float, c1: float, c2: float, score_fn: Callable[[Dict[str, float]], float]):
        self.search_space = search_space
        self.n_particles = n_particles
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.score_fn = score_fn
        self.particles = [self._init_particle() for _ in range(n_particles)]
        self.global_best = copy.deepcopy(self.particles[0].position)
        self.global_best_score = float('inf')

    def _sample_value(self, bounds):
        return random.uniform(bounds[0], bounds[1])

    def _init_particle(self) -> Particle:
        pos = {k: self._sample_value(v) for k, v in self.search_space.items()}
        vel = {k: 0.0 for k in self.search_space}
        return Particle(pos, vel, copy.deepcopy(pos), float('inf'))

    def step(self):
        for p in self.particles:
            score = self.score_fn(p.position)
            if score < p.best_score:
                p.best_score = score
                p.best_position = copy.deepcopy(p.position)
            if score < self.global_best_score:
                self.global_best_score = score
                self.global_best = copy.deepcopy(p.position)

        for p in self.particles:
            for key, bounds in self.search_space.items():
                r1 = random.random()
                r2 = random.random()
                cognitive = self.c1 * r1 * (p.best_position[key] - p.position[key])
                social = self.c2 * r2 * (self.global_best[key] - p.position[key])
                p.velocity[key] = self.w * p.velocity[key] + cognitive + social
                p.position[key] += p.velocity[key]
                p.position[key] = max(bounds[0], min(bounds[1], p.position[key]))

    def run(self, iterations: int):
        for _ in range(iterations):
            self.step()
        return self.global_best, self.global_best_score
