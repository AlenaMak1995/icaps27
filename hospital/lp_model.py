"""Finite decision tree over the real ward simulator, shared by all offers."""

from copy import deepcopy
from itertools import product

import numpy as np
from scipy.sparse import lil_matrix

from .hospital_2d import (
    HospitalWardEnv, MEANINGS, UNIT_ACTIONS, dispatch_action, patient_profiles,
)

ROLES = ("patient", "nurse")


class _MonitoredWard(HospitalWardEnv):
    def __init__(self, seed, cfg):
        # Disable the stochastic shield. Only the LP decides how much risk to use.
        super().__init__(meaning="m2", theta=0.0, cfg=cfg)
        self.reset(seed=seed)
        self.compliant = dict.fromkeys(MEANINGS, True)

    def _entry(self, room, actor):
        # Called on a successful crossing, before service changes the queue.
        if self.quiet and (actor == "Robot" or self.cfg.quiet_scope == "room"):
            for meaning in MEANINGS:
                self.compliant[meaning] &= self.exception_holds(room, meaning)
        super()._entry(room, actor)

    def advance(self, action, stop):
        self.set_window(*action)
        while self.t < stop:
            self._tick(dispatch_action(self))


def _effective(action):
    # When nobody requests elective care, all assignments lead to the same
    # trajectory as holding. Retain separate action histories for the policies.
    choices, unit = action
    return ((0,) * len(choices), "hold") if unit == "hold" or not any(choices) else action


class WardLPData:
    """States are (observed schedule index, previous joint actions).

    Each schedule has its own root. At each decision a joint action advances
    the deterministic simulator to the next decision or to the end of the
    night. Accumulate *all* costs and monitor values only on terminal edges.
    """

    def __init__(self, seeds, probabilities, cfg, profiles=None):
        self.seeds = seeds
        self.probabilities = probabilities
        self.cfg = cfg
        self.profiles = (patient_profiles(cfg) if profiles is None
                         else tuple(tuple(row) for row in profiles))
        if not self.profiles or len(self.profiles) != len(set(self.profiles)):
            raise ValueError("Supply distinct patient profiles")
        actions = tuple(product(self.profiles, UNIT_ACTIONS))
        histories = [()] + [(action,) for action in actions]
        self.nonterminal_states = list(product(range(len(seeds)), histories))
        self.state_index = {s: j for j, s in enumerate(self.nonterminal_states)}
        self.edges = [(s, a) for s in self.nonterminal_states for a in actions]
        self.E = len(self.edges)
        self.schedule_index = np.array([s[0] for s, _ in self.edges])
        self.patient_costs = np.zeros((6, self.E))
        self.unit_costs = np.zeros((3, self.E))
        self.wakeups = np.zeros((6, self.E))
        self.roommate_wakeups = np.zeros(self.E)
        self.q = {name: np.zeros(self.E) for name in (*MEANINGS, "no_urgent_miss")}
        self.b_flow = np.zeros(len(self.nonterminal_states))
        flow = lil_matrix((len(self.nonterminal_states), self.E))
        for i, seed in enumerate(seeds):
            root = self.state_index[i, ()]
            self.b_flow[root] = probabilities[i]
            initial = _MonitoredWard(seed, cfg)
            for profile in self.profiles:
                initial.set_window(profile, "hold")
            windows, outcomes = {}, {}
            for a, action in enumerate(actions):
                first = _effective(action)
                if first not in windows:
                    ward = deepcopy(initial)
                    ward.advance(first, cfg.quiet_end // 2)
                    windows[first] = ward
                child = self.state_index[i, (action,)]
                edge = root * len(actions) + a
                flow[root, edge] = 1
                flow[child, edge] = -1
                for b, second in enumerate(actions):
                    last = _effective(second)
                    if (first, last) not in outcomes:
                        night = deepcopy(windows[first])
                        night.advance(last, cfg.horizon)
                        outcomes[first, last] = night
                    night = outcomes[first, last]
                    terminal = child * len(actions) + b
                    flow[child, terminal] = 1
                    self.patient_costs[:, terminal] = night.patient_costs
                    self.unit_costs[:, terminal] = night.unit_costs
                    self.wakeups[:, terminal] = night.patient_wakeups
                    self.roommate_wakeups[terminal] = night.metrics["roommate_wakeups"]
                    for name, ok in night.compliant.items():
                        self.q[name][terminal] = ok
                    self.q["no_urgent_miss"][terminal] = night.metrics["urgent_misses"] == 0
        self.A_flow = flow.tocsr()
