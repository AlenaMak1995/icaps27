"""A spatial Gymnasium ward with task queues, people, and quiet-hours contracts.

The environment models a synthetic workflow. Time is in abstract simulation
ticks, and costs have arbitrary normalized units. It is not clinical software.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from functools import lru_cache
from numbers import Integral
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 21, 13
CENTERS = (3, 10, 17, 3, 10, 17)
WAIT, UP, DOWN, LEFT, RIGHT, SERVICE = range(6)
DELTAS = {UP: (0, -1), DOWN: (0, 1), LEFT: (-1, 0), RIGHT: (1, 0)}
MEANINGS = {"m0": "Broad", "m1": "Time-sensitive", "m2": "Urgent only"}
KINDS = {1: "routine", 2: "time-sensitive", 3: "urgent"}
STATION = (2, 6)
MAX_TASKS = 16
PATIENT_COUNT = 6
DEFAULT_PATIENTS_PER_ROOM = 1
# Patient action for the current window. Urgent calls bypass this choice.
WAIT_FOR_CARE, REQUEST_TIMED, REQUEST_ALL = range(3)
UNIT_ACTIONS = ("hold", "robot", "nurses")
PROVIDERS = ("Robot", "Nurse 1", "Nurse 2")


def patient_profiles(cfg):
    """Small menu of six-person decisions. Custom menus can vary each entry."""
    timed = (REQUEST_TIMED,) * PATIENT_COUNT
    willing = cfg.routine_at_night
    profiles = (
        (WAIT_FOR_CARE,) * PATIENT_COUNT,
        timed,
        tuple(REQUEST_ALL if yes else WAIT_FOR_CARE for yes in willing),
        tuple(REQUEST_ALL if yes else REQUEST_TIMED for yes in willing),
    )
    return tuple(dict.fromkeys(profiles))


def service_point(room):
    return CENTERS[room], 3 if room < 3 else 9


def bed_point(patient, patients_per_room=DEFAULT_PATIENTS_PER_ROOM):
    room, slot = divmod(patient, patients_per_room)
    return CENTERS[room] + (1, -1, 0)[slot], 2 if room < 3 else 10


def room_of(position):
    x, y = position
    for room, cx in enumerate(CENTERS):
        ymin, ymax = (1, 4) if room < 3 else (8, 11)
        if cx - 2 <= x <= cx + 2 and ymin <= y <= ymax:
            return room
    return None


# Reserve the bed row for patients. All room layouts use the same paths.
BED_CELLS = frozenset((cx + dx, 2 if r < 3 else 10)
                      for r, cx in enumerate(CENTERS) for dx in (-1, 0, 1))
FLOOR = frozenset(
    [(x, y) for x in range(1, 20) for y in range(5, 8)]
    + [(cx + dx, 3 if r < 3 else 9) for r, cx in enumerate(CENTERS)
       for dx in (-1, 0, 1)]
    + [(CENTERS[r], 4 if r < 3 else 8) for r in range(6)]
)
HUMAN_FLOOR = FLOOR | BED_CELLS


def shortest_path(start, goal, blocked=frozenset(), human=False):
    """Grid path; all positions, including actor positions, are actual cells."""
    start, goal = tuple(start), tuple(goal)
    floor = HUMAN_FLOOR if human else FLOOR
    if goal not in floor or (goal in blocked and goal != start):
        return []
    frontier, parent = deque([start]), {start: None}
    while frontier:
        cell = frontier.popleft()
        if cell == goal:
            path = []
            while cell is not None:
                path.append(cell)
                cell = parent[cell]
            return path[::-1]
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            other = cell[0] + dx, cell[1] + dy
            if other in floor and other not in blocked and other not in parent:
                parent[other] = cell
                frontier.append(other)
    return []


@lru_cache(maxsize=20000)
def static_path(start, goal, human=False):
    return tuple(shortest_path(start, goal, human=human))


def distance(start, goal):
    route = static_path(tuple(start), tuple(goal))
    return len(route) - 1 if route else 1000


def doorway_yield(current, others):
    """Offer the shared one-cell doorway to a person already further inside."""
    for r, cx in enumerate(CENTERS):
        door = (cx, 4 if r < 3 else 8)
        front = (cx, 5 if r < 3 else 7)
        inside = any(room_of(p) == r and p != door and p not in BED_CELLS for p in others)
        if current == door and inside and front not in others:
            return front
        if current == front and door in others:
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
                cell = current[0]+dx, current[1]+dy
                if cell in FLOOR and cell not in others and room_of(cell) is None:
                    return cell
    return None


@dataclass(frozen=True)
class WardConfig:
    quiet_end: int = 140
    horizon: int = 260
    patient_weight: float = 0.5
    patients_per_room: int = DEFAULT_PATIENTS_PER_ROOM
    quiet_scope: str = "room"
    routine_at_night: tuple = (True, False, True, False, True, False)
    # Sensitivity to a disturbance is independent of whether care is requested.
    sleep_weights: tuple = (0.25, 1., 0.25, 1., 0.25, 1.)

    def __post_init__(self):
        if self.quiet_scope not in ("robot", "room"):
            raise ValueError("Choose robot or room for quiet_scope")
        if type(self.patients_per_room) is not int or self.patients_per_room not in (1, 2, 3):
            raise ValueError("Choose one, two or three patients per room")
        if len(self.routine_at_night) != PATIENT_COUNT or any(
                type(x) is not bool for x in self.routine_at_night):
            raise ValueError("Supply six routine-visit preferences")
        if len(self.sleep_weights) != PATIENT_COUNT or any(
                not np.isfinite(w) or w < 0 for w in self.sleep_weights):
            raise ValueError("Supply six finite nonnegative sleep weights")
        if not 120 <= self.quiet_end < self.horizon <= 1000:
            raise ValueError("Use 120 <= quiet_end < horizon <= 1000")
        if not 0 <= self.patient_weight <= 1:
            raise ValueError("patient_weight must lie in [0,1]")


@dataclass
class CareTask:
    id: int
    room: int
    kind: int
    release: int
    deadline: int
    owner: int = 0  # Fixed nurse ID for urgent tasks
    completed_at: int = -1
    missed: bool = False
    patient: int = 0
    completed_by: str | None = None

    def pending(self, t):
        return self.release <= t and self.completed_at < 0


def make_schedule(seed, cfg):
    """Generate patient needs independently of their requests or room layout."""
    rng = np.random.default_rng(seed)
    patients = rng.permutation(PATIENT_COUNT).tolist()
    tasks = []

    def add(patient, kind, release, deadline, owner=0):
        tasks.append(CareTask(len(tasks), patient // cfg.patients_per_room, kind,
                              release, deadline, owner, patient=patient))

    for patient in range(PATIENT_COUNT):
        add(patient, 1, 0, cfg.horizon - 10)
    for release, patient in ((32, patients[0]), (74, patients[4])):
        add(patient, 1, release, cfg.horizon - 10)
    for i, (release, deadline) in enumerate(((8, 40), (38, 72), (69, 107), (98, 135))):
        jitter = int(rng.integers(-3, 4))
        add(patients[i], 2, release+jitter, deadline+jitter)
    for i, release in enumerate((46, 96)):
        add(patients[4+i], 3, release, release+40, owner=i+1)
    return tasks


class HospitalWardEnv(gym.Env):
    """Six-patient ward. Actions: wait, four grid moves, service room.

    In protected nights unauthorized quiet-time entries are blocked at the
    doorway. A contract with theta<1 permits a whole-night relaxed mode with
    probability 1-theta, sampled independently before the episode. Hence
    P(no forbidden entry during the complete night) >= theta by construction,
    assuming this shield is the only route into rooms. This is a restricted
    policy family, not a solution of a full chance-constrained spatial MDP.
    """
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 16}

    def __init__(self, meaning="m1", theta=1.0, cfg=None, render_mode=None):
        super().__init__()
        if meaning not in MEANINGS or not 0 <= theta <= 1:
            raise ValueError("Invalid contract")
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError("Unknown render mode")
        self.cfg = cfg or WardConfig()
        self.beds = tuple(bed_point(i, self.cfg.patients_per_room) for i in range(PATIENT_COUNT))
        self.residents = tuple(tuple(i for i, bed in enumerate(self.beds) if room_of(bed) == room)
                               for room in range(len(CENTERS)))
        self.meaning, self.theta, self.render_mode = meaning, float(theta), render_mode
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Dict({
            "clock": spaces.MultiDiscrete([self.cfg.horizon+1, 2, 2]),
            "robot": spaces.MultiDiscrete([WIDTH, HEIGHT]),
            "tasks": spaces.Box(0, self.cfg.horizon+1, (MAX_TASKS, 11), dtype=np.int32),
            "patients": spaces.Box(0, self.cfg.horizon+100, (6, 6), dtype=np.int32),
            "choices": spaces.MultiDiscrete([3]*PATIENT_COUNT + [3]),
            "nurses": spaces.Box(0, max(WIDTH, HEIGHT), (2, 2), dtype=np.int32),
            "contract": spaces.Box(np.array([0, 0], np.float32),
                                    np.array([2, 1], np.float32), dtype=np.float32),
        })
        self._figure = self._artist = None
        self.t = 0
        self.robot = STATION
        self.target_room = None
        self.tasks = []

    @property
    def quiet(self):
        return self.t < self.cfg.quiet_end

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scenario_seed = int(seed if seed is not None else self.np_random.integers(0, 2**31-1))
        self.scenario_seed = scenario_seed
        self.tasks = make_schedule(scenario_seed, self.cfg)
        risk_rng = np.random.default_rng(np.random.SeedSequence([scenario_seed, 65437]))
        self.relaxed_night = bool(risk_rng.random() < 1-self.theta)
        self.t, self.robot, self.target_room = 0, STATION, None
        self.patients = list(self.beds)
        self.patient_costs = [0.] * PATIENT_COUNT
        self.unit_costs = [0.] * 3
        self.patient_wakeups = [0] * PATIENT_COUNT
        self.set_window(tuple(REQUEST_ALL if w else REQUEST_TIMED
                              for w in self.cfg.routine_at_night), "robot")
        self.nurses = [(8, 7), (12, 7)]
        self.awake_until = [0]*6
        self.care_awake_until = [0]*6
        self.walk_indices = [0]*6
        self.walk_starts = [self.cfg.horizon+1]*6
        for patient, start in ((2, 56), (4, 105)):
            self.walk_starts[patient] = start

        self.violated = False
        keys = ("patient_cost", "nurse_cost", "quiet_robot_entries", "quiet_staff_entries",
                "wakeups", "roommate_wakeups", "care_awake_ticks", "robot_moves", "nurse_moves", "patient_moves",
                "completed", "deadline_misses", "urgent_misses", "forbidden_entries",
                "blocked_steps", "unserved")
        self.metrics = {key: 0.0 for key in keys}
        self.logs = [(0, "Night begins. Requests are queued; everyone has a position.")]
        self._released = set()
        self._announce_requests()
        return self._observation(), self._info()

    def pending(self, room=None):
        return [task for task in self.tasks if task.pending(self.t)
                and (room is None or task.room == room)]

    def set_window(self, choices, unit):
        """One standing instruction per patient for current and arriving needs."""
        choices = tuple(choices)
        if (len(choices) != PATIENT_COUNT or unit not in UNIT_ACTIONS
                or any(not isinstance(a, Integral) or isinstance(a, bool)
                       or a not in (WAIT_FOR_CARE, REQUEST_TIMED, REQUEST_ALL)
                       or (a == REQUEST_ALL and not willing)
                       for a, willing in zip(choices, self.cfg.routine_at_night))):
            raise ValueError("Invalid patient requests or unit assignment")
        self.choices, self.unit = choices, unit

    def requested(self, task):
        """Only released, unfinished needs may generate requests."""
        if not task.pending(self.t):
            return False
        if task.kind == 3 or not self.quiet:
            return True
        choice = self.choices[task.patient]
        return choice == REQUEST_ALL or (choice == REQUEST_TIMED and task.kind == 2)

    def assignee(self, task):
        if task.kind == 3:
            return task.owner
        if self.quiet and self.unit == "nurses" and self.requested(task):
            return 1 + task.room % 2
        return 0

    def can_serve(self, task, provider):
        # Preserve the eligibility checks even for manual SERVICE and bundling.
        if not self.requested(task):
            return False
        if task.kind == 3:
            return provider in (1, 2) and task.owner == provider
        return (not self.quiet or self.unit != "hold") and self.assignee(task) == provider

    def _charge_patient(self, patient, amount):
        self.patient_costs[patient] += amount
        self.metrics["patient_cost"] += amount

    def _charge_unit(self, provider, amount):
        self.unit_costs[provider] += amount
        self.metrics["nurse_cost"] += amount

    def exception_holds(self, room, meaning=None):
        meaning = self.meaning if meaning is None else meaning
        due = [task for task in self.pending(room) if self.requested(task)]
        if any(task.kind == 3 for task in due):
            return True
        if meaning == "m0":
            return bool(due)
        if meaning == "m1":
            return any(task.kind == 2 and task.deadline < self.cfg.quiet_end for task in due)
        return False

    def entry_allowed(self, room):
        return not self.quiet or self.exception_holds(room) or self.relaxed_night

    def occupied(self, except_patient=None, except_nurse=None):
        cells = {tuple(p) for i, p in enumerate(self.patients) if i != except_patient}
        cells.update(tuple(p) for i, p in enumerate(self.nurses) if i != except_nurse)
        return cells

    def _log(self, text):
        self.logs.append((self.t, text))

    def _announce_requests(self):
        for task in self.tasks:
            if task.release <= self.t and task.id not in self._released:
                self._released.add(task.id)
                self._log(f"P{task.patient+1}: {KINDS[task.kind]} need, deadline {task.deadline}.")

    def _entry(self, room, actor):
        if not self.quiet:
            return
        if (actor == "Robot" or self.cfg.quiet_scope == "room") and not self.exception_holds(room):
            self.violated = True
            self.metrics["forbidden_entries"] += 1
        key = "quiet_robot_entries" if actor == "Robot" else "quiet_staff_entries"
        self.metrics[key] += 1
        provider = PROVIDERS.index(actor)
        recipients = {t.patient for t in self.pending(room) if self.can_serve(t, provider)}
        for i in self.residents[room]:
            if self.patients[i] != self.beds[i]:
                continue
            wakes = self.awake_until[i] <= self.t
            self._charge_patient(i, self.cfg.sleep_weights[i] * (0.4 + 2.0 * wakes))
            if wakes:
                self.metrics["wakeups"] += 1
                self.patient_wakeups[i] += 1
                if recipients and i not in recipients:
                    self.metrics["roommate_wakeups"] += 1
                self._log(f"{actor} enters room {room+1} and wakes P{i+1}.")
            self.awake_until[i] = max(self.awake_until[i], self.t+12)
            self.care_awake_until[i] = max(self.care_awake_until[i], self.t+12)

    def _complete_room(self, room, actor):
        provider = PROVIDERS.index(actor)
        tasks = [t for t in self.pending(room) if self.can_serve(t, provider)]
        if not tasks:
            return
        for task in tasks:
            task.completed_at = self.t
            task.completed_by = actor
        self.metrics["completed"] += len(tasks)
        self._charge_unit(provider, (0.45 if provider == 0 else 0.9) + 0.15 * len(tasks))
        self._log(f"{actor} completes {len(tasks)} task(s) in room {room+1}.")

    def _move_humans(self):
        for i, bed in enumerate(self.beds):
            phase = self.walk_indices[i]
            if self.t < self.walk_starts[i] or phase == 3:
                continue
            room = room_of(bed)
            if phase == 0:
                self.walk_indices[i] = phase = 1
                self._log(f"Patient P{i+1} gets up for a corridor walk.")
            target = (10, 7) if phase == 1 else bed
            blocked = self.occupied(except_patient=i) | {self.robot}
            current = self.patients[i]
            care_inside = any(room_of(p) == room for p in [self.robot, *self.nurses])
            door = (CENTERS[room], 4 if room < 3 else 8)
            if phase == 2 and care_inside and (room_of(current) != room or current == door):
                target = (CENTERS[room]+1, 5 if room < 3 else 7)
            if current == target:
                if phase == 1:
                    self.walk_indices[i] = 2
                elif current == bed:
                    self.walk_indices[i] = 3
                    self._log(f"Patient P{i+1} returns to bed.")
                continue
            path = shortest_path(current, target, blocked, human=True)
            if len(path) > 1:
                self.patients[i] = path[1]
                self.awake_until[i] = self.t+12
                self.metrics["patient_moves"] += 1
        for nurse in range(2):
            # A nurse with an elective task must yield the whole approach to
            # the assigned urgent responder, not just the doorway cell.
            calls = sorted((t for t in self.pending() if t.kind == 3),
                           key=lambda t: (t.deadline, t.id))
            priority = {}
            for call in calls:
                priority.setdefault(call.room, call.owner)
            jobs = [t for t in self.pending()
                    if self.can_serve(t, nurse+1)
                    and priority.get(t.room, nurse+1) == nurse+1
                    and (self.cfg.quiet_scope == "robot"
                         or room_of(self.nurses[nurse]) == t.room or self.entry_allowed(t.room))]
            if jobs:
                next_job = min(jobs, key=lambda t: (-t.kind, t.deadline, t.id))
                goal = service_point(next_job.room)
            else:
                patrol = ((5, 6), (15, 6), (10, 6))
                goal = patrol[((self.t+nurse*29)//34+nurse) % len(patrol)]
            current = self.nurses[nurse]
            yield_to = doorway_yield(current, self.occupied(except_nurse=nurse) | {self.robot})
            if yield_to is not None:
                goal = yield_to
            # Corridor staff yield the doorway to an urgent response and to
            # people leaving a room. This prevents a stationary patrol goal
            # from blocking a one-cell doorway indefinitely.
            door_rooms = [r for r, owner in priority.items() if owner != nurse+1]
            door_rooms += [room_of(p) for p in [self.robot, *self.nurses]
                           if room_of(p) is not None and p != current]
            if current in [(CENTERS[r],5 if r < 3 else 7) for r in door_rooms]:
                blocked = self.occupied(except_nurse=nurse) | {self.robot}
                free = [(current[0]+dx,current[1]+dy) for dx,dy in ((1,0),(-1,0),(0,-1),(0,1))]
                free = [p for p in free if p in FLOOR and p not in blocked and room_of(p) is None]
                if free:
                    goal = free[0]
            if current == goal:
                room = room_of(current)
                if room is not None and current == service_point(room) and jobs:
                    self._complete_room(room, f"Nurse {nurse+1}")
                continue
            blocked = self.occupied(except_nurse=nurse) | {self.robot}
            # Route around the whole queue. Following the static path again
            # after a sidestep can lead to oscillation beside a busy doorway.
            if calls:
                blocked.update((CENTERS[r], 5 if r < 3 else 7)
                               for r, owner in priority.items() if owner != nurse+1 and room_of(current) != r)
            route = shortest_path(current, goal, blocked) if calls else static_path(current, goal)
            if not calls and len(route) > 1 and route[1] in blocked:
                route = shortest_path(current, goal, blocked)
            if len(route) > 1:
                next_cell = route[1]
                old_room, new_room = room_of(current), room_of(next_cell)
                if (old_room is None and new_room is not None and self.cfg.quiet_scope == "room"
                        and not self.entry_allowed(new_room)):
                    continue
                self.nurses[nurse] = next_cell
                self.metrics["nurse_moves"] += 1
                self._charge_unit(nurse+1, 0.045)
                if old_room is None and new_room is not None:
                    self._entry(new_room, f"Nurse {nurse+1}")

    def step(self, action):
        if not self.tasks or self.t >= self.cfg.horizon:
            raise RuntimeError("Call reset before a new episode")
        if not self.action_space.contains(action):
            raise ValueError("Action must be 0..5")
        before_p, before_n = self.metrics["patient_cost"], self.metrics["nurse_cost"]
        denied = self._tick(action)
        p = self.metrics["patient_cost"] - before_p
        n = self.metrics["nurse_cost"] - before_n
        reward = -self.cfg.patient_weight*p-(1-self.cfg.patient_weight)*n
        info = self._info()
        info["entry_denied"] = denied
        return self._observation(), float(reward), self.t == self.cfg.horizon, False, info

    def _tick(self, action):
        """Advance one tick without building an observation during LP enumeration."""
        self._announce_requests()
        denied = False
        if action in DELTAS:
            dx, dy = DELTAS[int(action)]
            destination = self.robot[0]+dx, self.robot[1]+dy
            previous_room, target_room = room_of(self.robot), room_of(destination)
            entering = previous_room is None and target_room is not None
            if destination not in FLOOR or destination in self.occupied():
                self.metrics["blocked_steps"] += 1
            elif entering and not self.entry_allowed(target_room):
                denied = True
                self.metrics["blocked_steps"] += 1
                self._log(f"Quiet-hours shield blocks entry to P{target_room+1}.")
            else:
                if entering:
                    self._entry(target_room, "Robot")
                self.robot = destination
                self.metrics["robot_moves"] += 1
                self._charge_unit(0, 0.055)
        elif action == SERVICE:
            room = room_of(self.robot)
            if room is not None and self.robot == service_point(room):
                self._complete_room(room, "Robot")
        self._move_humans()
        for task in self.pending():
            if task.deadline <= self.t and not task.missed:
                task.missed = True
                if task.kind == 2:
                    self.metrics["deadline_misses"] += 1
                    self._charge_patient(task.patient, 6.0)
                    self._charge_unit(self.assignee(task), 3.0)
                elif task.kind == 3:
                    self.metrics["urgent_misses"] += 1
                    self._charge_patient(task.patient, 100.0)
                    self._charge_unit(self.assignee(task), 100.0)
                self._log(f"P{task.patient+1}: {KINDS[task.kind]} need passes its deadline.")
            if task.kind == 2 and task.missed:
                self._charge_patient(task.patient, 0.28)
                self._charge_unit(self.assignee(task), 0.12)
            if task.kind == 1:
                self._charge_unit(self.assignee(task), 0.003)
        if self.quiet:
            for i, until in enumerate(self.care_awake_until):
                if until > self.t:
                    self.metrics["care_awake_ticks"] += 1
                    self._charge_patient(i, 0.03 * self.cfg.sleep_weights[i])
        self.t += 1
        if self.t == self.cfg.quiet_end:
            self._log("Morning begins. Quiet-hours entry restriction ends.")
        self._announce_requests()
        terminated = self.t == self.cfg.horizon
        if terminated:
            unfinished = [task for task in self.tasks if task.completed_at < 0]
            self.metrics["unserved"] = float(len(unfinished))
            for task in unfinished:
                self._charge_patient(task.patient, {1: 0.1, 2: 15., 3: 100.}[task.kind])
                self._charge_unit(self.assignee(task), {1: 1.5, 2: 8., 3: 100.}[task.kind])
            self._log("Episode complete.")
        return denied

    def _observation(self):
        tasks = np.zeros((MAX_TASKS, 11), dtype=np.int32)
        for i, task in enumerate(self.tasks):
            tasks[i] = [1, task.room, task.kind, task.release, task.deadline,
                        int(task.completed_at >= 0), max(0, task.completed_at+1),
                        int(task.missed), task.owner, task.patient, int(self.requested(task))]
        patients = np.array([[*self.patients[r], max(0, self.awake_until[r]-self.t),
                              self.walk_indices[r], self.walk_starts[r],
                              max(0, self.care_awake_until[r]-self.t)] for r in range(6)], dtype=np.int32)
        return {"clock": np.array([self.t, int(self.quiet), int(self.relaxed_night)], dtype=np.int64),
                "choices": np.array([*self.choices, UNIT_ACTIONS.index(self.unit)], dtype=np.int64),
                "robot": np.array(self.robot, dtype=np.int64), "tasks": tasks,
                "patients": patients, "nurses": np.array(self.nurses, dtype=np.int32),
                "contract": np.array([int(self.meaning[1]), self.theta], dtype=np.float32)}

    def _info(self):
        return {"patient_costs": tuple(self.patient_costs), "unit_costs": tuple(self.unit_costs),
                "patient_wakeups": tuple(self.patient_wakeups), "metrics": dict(self.metrics), "whole_night_compliant": not self.violated,
                "meaning": self.meaning, "theta": self.theta, "relaxed_night": self.relaxed_night}

    def snapshot(self, label=None):
        return {"tick": self.t, "quiet_end": self.cfg.quiet_end, "horizon": self.cfg.horizon,
                "meaning": self.meaning, "theta": self.theta, "relaxed_night": self.relaxed_night,
                "robot": list(self.robot), "target_room": self.target_room,
                "patients": [list(p) for p in self.patients], "nurses": [list(p) for p in self.nurses],
                "quiet_scope": self.cfg.quiet_scope, "beds": self.beds, "preferences": self.cfg.routine_at_night,
                "choices": self.choices, "unit": self.unit,
                "costs": tuple(self.patient_costs), "wakeups": tuple(self.patient_wakeups),
                "awake_until": list(self.awake_until), "metrics": dict(self.metrics),
                "tasks": [dict(asdict(task), requested=self.requested(task)) for task in self.tasks], "logs": list(self.logs[-4:]),
                "label": label or MEANINGS[self.meaning], "violated": self.violated}

    def render(self):
        frame = render_snapshot(self.snapshot())
        if self.render_mode == "human":
            import matplotlib.pyplot as plt
            if self._figure is None:
                plt.ion()
                self._figure, ax = plt.subplots(figsize=(12.2, 8))
                ax.axis("off")
                self._figure.tight_layout(pad=0)
                self._artist = ax.imshow(frame)
            else:
                self._artist.set_data(frame)
            self._figure.canvas.draw_idle()
            plt.pause(1/self.metadata["render_fps"])
            return None
        return frame

    def close(self):
        if self._figure is not None:
            import matplotlib.pyplot as plt
            plt.close(self._figure)
        self._figure = self._artist = None


def dispatch_action(env, *, kinds=(1, 2)):
    """Transparent baseline controller: deadline-first visits and room bundling.

    kinds selects which requests may initiate a trip. Service still bundles.
    Urgent tasks always stay with the assigned nurse.
    """
    current_room = room_of(env.robot)
    yield_to = doorway_yield(env.robot, env.occupied())
    if yield_to is not None:
        delta = yield_to[0]-env.robot[0], yield_to[1]-env.robot[1]
        return next(action for action, change in DELTAS.items() if delta == change)
    if (current_room is not None and env.robot == service_point(current_room)
            and any(env.can_serve(t, 0) for t in env.pending(current_room))):
        env.target_room = current_room
        return SERVICE
    candidates = []
    for task in env.pending():
        if task.kind not in kinds or not env.can_serve(task, 0):
            continue
        if current_room != task.room and not env.entry_allowed(task.room):
            continue
        if any(other.kind == 3 and other.room == task.room for other in env.pending()):
            continue  # leave the doorway available for the responding nurse
        if current_room != task.room and any(room_of(nurse) == task.room for nurse in env.nurses):
            continue  # let staff exit before queuing at this room's doorway
        if current_room != task.room and any(
                room_of(env.patients[i]) == task.room and env.patients[i] != env.beds[i]
                for i in env.residents[task.room]):
            continue  # a patient already walking through this room has priority
        d = distance(env.robot, service_point(task.room))
        priority = (0, task.deadline, d, task.id) if task.kind == 2 else (1, d, task.release, task.id)
        candidates.append((priority, task.room))
    if candidates:
        _, room = min(candidates)
        goal = service_point(room)
        env.target_room = room
    else:
        goal, env.target_room = STATION, None
    if env.robot == goal:
        return WAIT
    blocked = env.occupied()
    route = shortest_path(env.robot, goal, blocked)
    if len(route) < 2:
        return WAIT
    dx, dy = route[1][0]-env.robot[0], route[1][1]-env.robot[1]
    return next(action for action, delta in DELTAS.items() if delta == (dx, dy))


def run_episode(meaning="m1", theta=1., seed=7, cfg=None, record=False, label=None):
    env = HospitalWardEnv(meaning, theta, cfg)
    env.reset(seed=seed)
    records = [env.snapshot(label)] if record else []
    while env.t < env.cfg.horizon:
        _, _, done, _, info = env.step(dispatch_action(env))
        if record:
            records.append(env.snapshot(label))
    summary = dict(info["metrics"], compliance=float(info["whole_night_compliant"]),
                   relaxed_night=float(info["relaxed_night"]))
    env.close()
    return summary, records


# Deterministic, code-drawn graphics: no downloaded assets or image model needed.
@lru_cache(maxsize=30)
def font(size, bold=False):
    for name in (("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf") if bold else
                 ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render_snapshot(s):
    im = Image.new("RGB", (1220, 800), "#f4f6fa")
    d = ImageDraw.Draw(im)
    ink, muted, purple, teal = "#182a44", "#63738a", "#7563ed", "#148b8a"
    d.rounded_rectangle((18, 16, 1202, 784), radius=22, fill="white")
    d.text((40, 33), "THE NIGHT WARD", font=font(14, True), fill=teal)
    d.text((40, 58), "Hospital care, under a shared norm", font=font(29, True), fill=ink)
    beds = [tuple(b) for b in s["beds"]]
    rooms = sorted({room_of(b) for b in beds})
    subtitle = f"{len(rooms)} rooms  /  six patients  /  one service robot  /  two nurses"
    d.text((40, 101), subtitle, font=font(15), fill=muted)
    badge = "QUIET HOURS" if s["tick"] < s["quiet_end"] else "MORNING"
    d.rounded_rectangle((1003, 38, 1178, 76), radius=18, fill="#eef0fe" if badge == "QUIET HOURS" else "#fff2d7")
    d.text((1020, 48), badge, font=font(14, True), fill=purple if badge == "QUIET HOURS" else "#997222")
    d.text((1020, 91), f"Step {s['tick']:03d} / {s['horizon']}", font=font(15), fill=muted)

    ox, oy, tile = 35, 155, 36
    def xy(p):
        return ox+(p[0]+0.5)*tile, oy+(p[1]+0.5)*tile
    def box(x0,y0,x1,y1):
        return (ox+x0*tile, oy+y0*tile, ox+x1*tile, oy+y1*tile)
    d.rounded_rectangle((36, 151, 797, 647), radius=15, fill="#edf2f7")
    d.rectangle(box(1, 5, 20, 8), fill="#e1e9f0")
    for x in range(1, 20):
        for y in range(5, 8):
            d.rectangle(box(x,y,x+1,y+1), outline="#d5dfe8")

    pending = [task for task in s["tasks"] if task["requested"]]
    for r in rooms:
        cx = CENTERS[r]
        residents = [i for i, bed in enumerate(beds) if room_of(bed) == r]
        top = 1 if r < 3 else 8
        bounds = box(cx-2, top, cx+3, top+4)
        x0, y0, _, _ = bounds
        target = s["target_room"] == r
        d.rounded_rectangle(bounds, radius=9, fill="#f8faff",
                            outline=purple if target else "#b9c6d6", width=3 if target else 2)
        d.text((x0+10,y0+7), f"ROOM {r+1}", font=font(11,True), fill=ink)
        door_y = 5 if r < 3 else 8
        d.line((ox+cx*tile+3, oy+door_y*tile, ox+(cx+1)*tile-3, oy+door_y*tile),
               fill="#99b2bd", width=6)
        for i in residents:
            bx, by = xy(beds[i])
            in_bed = tuple(s["patients"][i]) == beds[i]
            sleeping = s["tick"] < s["quiet_end"] and s["awake_until"][i] <= s["tick"] and in_bed
            d.rounded_rectangle((bx-15,by-20,bx+15,by+20),radius=5,
                                fill="#aebed7" if sleeping else "#f3ceb0")
            d.rounded_rectangle((bx-12,by-16,bx+12,by-5),radius=3,fill="white")
            if in_bed:
                d.ellipse((bx-7,by-15,bx+7,by-1),fill="#edb997")
                d.rounded_rectangle((bx-12,by,bx+12,by+16),radius=3,
                                    fill="#839dca" if sleeping else "#d6956f")
            d.text((bx,by+23), f"P{i+1}", anchor="mt", font=font(11,True), fill=ink)
            if sleeping:
                d.text((bx+8,by-26), "z", font=font(12,True), fill=purple)
        room_tasks = [t for t in pending if t["room"] == r]
        text = ""
        # Keep the status clear of the one-cell doorway and service point.
        if room_tasks:
            labels = [f"{label} {sum(t['kind']==k for t in room_tasks)}"
                      for k,label in [(1,"R"),(2,"T"),(3,"!")] if any(t["kind"]==k for t in room_tasks)]
            text = "    ".join(labels)
        d.text((x0+10, y0+(114 if r < 3 else 26)), text or "No requests",
               font=font(11,True), fill=teal if room_tasks else muted)
        if len(rooms) <= 3:
            # The unused lower row displays each patient's own preferences.
            bounds = box(cx-2.6, 8.2, cx+3.6, 12.5)
            x, y = bounds[:2]
            d.rounded_rectangle(bounds, radius=9, fill="white", outline="#d6e0ef")
            d.text((x+12,y+10), f"ROOM {r+1}    /    NIGHT VISITS", font=font(11,True), fill=muted)
            for j, i in enumerate(residents):
                line = y + 34 + 38*j
                willing = s["preferences"][i]
                color = teal if willing else purple
                d.text((x+12,line), f"P{i+1}", font=font(13,True), fill=ink)
                d.text((x+44,line), "Routine OK" if willing else "Prefers sleep",
                       font=font(12,True), fill=color)
                d.text((x+44,line+16), f"Wakeups {s['wakeups'][i]}    Cost {s['costs'][i]:.2f}",
                       font=font(11),fill=muted)
                d.ellipse((x+194,line+4,x+203,line+13),fill=color)
    if len(rooms) == 3:
        d.text((55,617), "Blue beds: asleep     /     Amber beds: awake     /     Empty beds: walking",
               font=font(12),fill=muted)

    sx,sy=xy(STATION)
    d.rounded_rectangle((sx-20,sy-17,sx+20,sy+17),radius=7,fill="#c3d1e0",outline="#9caec4")
    d.text((sx-18,sy+20),"DOCK",font=font(9,True),fill=muted)
    # The route preview is a shortest spatial path; the live controller yields to people.
    if s["target_room"] is not None:
        route = static_path(tuple(s["robot"]),service_point(s["target_room"]))
        for p in route[1:]:
            x,y=xy(p)
            d.ellipse((x-2,y-2,x+2,y+2),fill="#ac9df6")

    def person(position,color,letter):
        x,y=xy(position)
        phase = 2 if (s["tick"]//2)%2 else -2
        d.ellipse((x-11,y+11,x+11,y+18),fill="#bac7d5")
        d.line((x-5,y+5,x-6+phase,y+15),fill=color,width=4)
        d.line((x+5,y+5,x+6-phase,y+15),fill=color,width=4)
        d.rounded_rectangle((x-10,y-7,x+10,y+9),radius=6,fill=color)
        d.ellipse((x-7,y-18,x+7,y-4),fill="#edc7a7")
        d.text((x-4,y-7),letter,font=font(10,True),fill="white")

    for r,p in enumerate(s["patients"]):
        if tuple(p) != beds[r]:
            person(p,"#c57488",str(r+1))
    for i,p in enumerate(s["nurses"]):
        person(p,teal if i == 0 else "#3f8dba","+")
    rx,ry=xy(s["robot"])
    d.ellipse((rx-17,ry+10,rx+17,ry+21),fill="#b8bfd4")
    d.rounded_rectangle((rx-17,ry-15,rx+17,ry+14),radius=10,fill=purple,outline="#5e4acc",width=2)
    d.rounded_rectangle((rx-12,ry-9,rx+12,ry+3),radius=5,fill="#ece9ff")
    d.ellipse((rx-7,ry-6,rx-3,ry-2),fill="#5640b4")
    d.ellipse((rx+3,ry-6,rx+7,ry-2),fill="#5640b4")
    d.line((rx,ry-15,rx,ry-22),fill=purple,width=2)
    d.ellipse((rx-3,ry-25,rx+3,ry-19),fill="#e4a12d")

    px=827
    d.text((px,161), "QUIET HOURS   /   " + ("ROBOT" if s["quiet_scope"] == "robot" else "ALL VISITS"), font=font(11,True),fill=muted)
    d.text((px,184),f"{s['meaning']}  /  {MEANINGS[s['meaning']]}",font=font(19,True),fill=ink)
    d.text((px,215),f"Whole-night requirement: {s['theta']:.0%}",font=font(13),fill=muted)
    mode="Relaxed night drawn" if s["relaxed_night"] else "Doorway shield active"
    d.text((px,238),mode,font=font(13,True),fill="#bf6c36" if s["relaxed_night"] else teal)
    m=s["metrics"]
    stats=[("TASKS DONE",f"{int(m['completed'])} / {len(s['tasks'])}"),
           ("CARE WAKEUPS",str(int(m['wakeups']))),
           ("LATE WINDOWS",str(int(m['deadline_misses']))),
           ("ROBOT NIGHT ENTRIES",str(int(m['quiet_robot_entries'])))]
    for i,(label,value) in enumerate(stats):
        x=px+(i%2)*178
        y=280+(i//2)*91
        d.rounded_rectangle((x,y,x+165,y+77),radius=10,fill="#f2f5f9")
        d.text((x+12,y+10),label,font=font(9,True),fill=muted)
        d.text((x+12,y+30),value,font=font(27,True),fill=ink)
    d.text((px,479),"OUTCOMES SO FAR",font=font(11,True),fill=muted)
    d.text((px,504),f"Patient cost   {m['patient_cost']:.1f}",font=font(16,True),fill=ink)
    d.text((px,534),f"Nursing cost  {m['nurse_cost']:.1f}",font=font(16,True),fill=ink)
    layout = ("One patient per room" if len(rooms) == PATIENT_COUNT else
              f"Roommate wakeups   {int(m['roommate_wakeups'])}")
    d.text((px,565),layout,font=font(13,True),fill=purple)
    d.text((px,590),"Urgent requests: fixed staff response.",font=font(11),fill=muted)
    d.text((px,612),"R routine   T time-sensitive   ! urgent",font=font(10),fill=muted)

    d.text((43,664),"LIVE WARD LOG",font=font(10,True),fill=teal)
    for i,(t,text) in enumerate(s["logs"][-3:]):
        d.text((43,686+i*23),f"{t:03d}   {text}",font=font(13),fill=ink if i == 2 else muted)
    d.text((831,681),"Purple: service robot",font=font(12,True),fill=purple)
    d.text((831,705),"Teal / blue: nurses  |  rose: patients",font=font(11),fill=muted)
    d.text((831,738),"Synthetic workflow. Time uses abstract ticks.",font=font(10),fill=muted)
    progress=s["tick"]/s["horizon"]
    d.rounded_rectangle((40,764,1178,769),radius=2,fill="#e4e9f0")
    if progress>0:
        d.rounded_rectangle((40,764,40+1138*progress,769),radius=2,fill=purple)
    return np.asarray(im)


ENV_ID="HospitalQuietHours2D-v0"
if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID,entry_point=HospitalWardEnv)