"""Finite decision tree over the real ward simulator, shared by all offers."""

from copy import deepcopy
from itertools import product

import numpy as np
from scipy.sparse import lil_matrix

from .hospital_2d import HospitalWardEnv, MEANINGS, dispatch_action

ROLES = ("patient", "nurse")
ACTIONS = tuple(product((0, 1), repeat=2))


class _MonitoredWard(HospitalWardEnv):
    def __init__(self, seed):
        # Disable the stochastic shield. Only the LP decides how much risk to use.
        super().__init__(meaning="m2", theta=0.0)
        self.reset(seed=seed)
        self.compliant = dict.fromkeys(MEANINGS, True)

    def _entry(self, room, actor):
        # Called on a successful crossing, before service changes the queue.
        if actor == "Robot" and self.quiet:
            for meaning in MEANINGS:
                self.compliant[meaning] &= self.exception_holds(room, meaning)
        super()._entry(room, actor)

    def advance(self, action, stop):
        """Choose which requests can initiate trips during this window."""
        routine, time_sensitive = action
        kinds = tuple(k for k, enabled in ((1, routine), (2, time_sensitive)) if enabled)
        while self.t < stop:
            self.step(dispatch_action(self, kinds=kinds if self.quiet else (1, 2)))


class WardLPData:
    """States are (observed schedule index, previous joint actions).

    Each schedule has its own root. At each decision a joint action advances
    the deterministic simulator to the next decision or to the end of the
    night. Accumulate *all* costs and monitor values only on terminal edges.
    """

    def __init__(self, seeds, probabilities):
        self.seeds = seeds
        self.probabilities = probabilities
        histories = [()] + [(action,) for action in ACTIONS]
        self.nonterminal_states = list(product(range(len(seeds)), histories))
        self.state_index = {s: j for j, s in enumerate(self.nonterminal_states)}
        self.edges = [(s, a) for s in self.nonterminal_states for a in ACTIONS]
        self.E = len(self.edges)
        self.schedule_index = np.array([s[0] for s, _ in self.edges])
        self.C = np.zeros((2, self.E))
        self.q = {name: np.zeros(self.E) for name in (*MEANINGS, "no_urgent_miss")}
        self.b_flow = np.zeros(len(self.nonterminal_states))
        flow = lil_matrix((len(self.nonterminal_states), self.E))
        for i, seed in enumerate(seeds):
            root = self.state_index[i, ()]
            self.b_flow[root] = probabilities[i]
            initial = _MonitoredWard(seed)
            for a, action in enumerate(ACTIONS):
                ward = deepcopy(initial)
                ward.advance(action, ward.cfg.quiet_end // 2)
                child = self.state_index[i, (action,)]
                edge = root * len(ACTIONS) + a
                flow[root, edge] = 1
                flow[child, edge] = -1
                for b, second in enumerate(ACTIONS):
                    night = deepcopy(ward)
                    night.advance(second, night.cfg.horizon)
                    terminal = child * len(ACTIONS) + b
                    flow[child, terminal] = 1
                    self.C[:, terminal] = [night.metrics[r + "_cost"] for r in ROLES]
                    for name, ok in night.compliant.items():
                        self.q[name][terminal] = ok
                    self.q["no_urgent_miss"][terminal] = night.metrics["urgent_misses"] == 0
        self.A_flow = flow.tocsr()
