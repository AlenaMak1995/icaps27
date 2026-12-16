"""A spatial Gymnasium ward with task queues, people, and quiet-hours contracts.

The environment models a synthetic workflow. Time is in abstract simulation
ticks, and costs have arbitrary normalized units. It is not clinical software.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from functools import lru_cache
from typing import Optional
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


def service_point(room):
    return CENTERS[room], 3 if room < 3 else 9


def bed_point(room):
    return CENTERS[room] + 1, 2 if room < 3 else 10


def room_of(position):
    x, y = position
    for room, cx in enumerate(CENTERS):
        ymin, ymax = (1, 4) if room < 3 else (8, 11)
        if cx - 2 <= x <= cx + 2 and ymin <= y <= ymax:
            return room
    return None


FLOOR = frozenset(
    [(x, y) for x in range(1, 20) for y in range(5, 8)]
    + [(CENTERS[r] + dx, y) for r in range(6) for dx in (-1, 0, 1)
       for y in ((2, 3) if r < 3 else (9, 10))
       if (CENTERS[r] + dx, y) != bed_point(r)]
    + [(CENTERS[r], 4 if r < 3 else 8) for r in range(6)]
)
HUMAN_FLOOR = FLOOR | frozenset(bed_point(r) for r in range(6))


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
        inside = any(room_of(p) == r and p not in (door, bed_point(r)) for p in others)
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

    def __post_init__(self):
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
    owner: int = 0  # 0 = robot workflow; 1/2 = fixed urgent staff assignment
    completed_at: int = -1
    missed: bool = False

    def pending(self, t):
        return self.release <= t and self.completed_at < 0


def make_schedule(seed, cfg):
    """Pre-generate requests so contracts see the same exogenous workload."""
    rng = np.random.default_rng(seed)
    rooms = rng.permutation(6).tolist()
    tasks = [CareTask(r, r, 1, 0, cfg.horizon - 10) for r in range(6)]
    for release, room in ((32, rooms[0]), (74, rooms[4])):
        tasks.append(CareTask(len(tasks), room, 1, release, cfg.horizon - 10))
    for i, (release, deadline) in enumerate(((8, 40), (38, 72), (69, 107), (98, 135))):
        jitter = int(rng.integers(-3, 4))
        tasks.append(CareTask(len(tasks), rooms[i], 2, release+jitter, deadline+jitter))
    for i, release in enumerate((46, 96)):
        tasks.append(CareTask(len(tasks), rooms[4+i], 3, release, release+40, owner=i+1))
    return tasks


class HospitalWardEnv(gym.Env):
    """Six-room ward. Actions: wait, four grid moves, service room.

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
        self.meaning, self.theta, self.render_mode = meaning, float(theta), render_mode
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Dict({
            "clock": spaces.MultiDiscrete([self.cfg.horizon+1, 2, 2]),
            "robot": spaces.MultiDiscrete([WIDTH, HEIGHT]),
            "tasks": spaces.Box(0, self.cfg.horizon+1, (MAX_TASKS, 9), dtype=np.int32),
            "patients": spaces.Box(0, self.cfg.horizon+100, (6, 6), dtype=np.int32),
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
        self.patients = [bed_point(r) for r in range(6)]
        self.nurses = [(8, 7), (12, 7)]
        self.awake_until = [0]*6
        self.care_awake_until = [0]*6
        self.walk_indices = [0]*6
        self.walk_starts = [self.cfg.horizon+1]*6
        for room, start in ((2, 56), (4, 105)):
            self.walk_starts[room] = start
        self.walk_routes = []
        for room in range(6):
            route = list(static_path(bed_point(room), (10, 7), True))
            self.walk_routes.append(route + route[-2::-1])
        self.violated = False
        keys = ("patient_cost", "nurse_cost", "quiet_robot_entries", "quiet_staff_entries",
                "wakeups", "care_awake_ticks", "robot_moves", "nurse_moves", "patient_moves",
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

    def exception_holds(self, room, meaning=None):
        meaning = self.meaning if meaning is None else meaning
        due = self.pending(room)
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
                self._log(f"P{task.room+1}: {KINDS[task.kind]} request; deadline {task.deadline}.")

    def _entry(self, room, actor):
        if self.quiet:
            self.metrics["quiet_robot_entries" if actor == "Robot" else "quiet_staff_entries"] += 1
            self.metrics["patient_cost"] += 0.4
            in_bed = self.patients[room] == bed_point(room)
            if in_bed and self.awake_until[room] <= self.t:
                self.metrics["wakeups"] += 1
                self.metrics["patient_cost"] += 2.0
                self._log(f"{actor} enters P{room+1}; patient wakes.")
            else:
                self._log(f"{actor} enters P{room+1}.")
            self.awake_until[room] = max(self.awake_until[room], self.t+12)
            self.care_awake_until[room] = max(self.care_awake_until[room], self.t+12)

    def _complete_room(self, room, actor):
        tasks = self.pending(room)
        if actor != "Robot":
            tasks = [task for task in tasks if task.kind == 3]
        if not tasks:
            return
        for task in tasks:
            task.completed_at = self.t
        self.metrics["completed"] += len(tasks)
        self.metrics["nurse_cost"] += (0.45 if actor == "Robot" else 0.9) + 0.15*len(tasks)
        self._log(f"{actor} completes {len(tasks)} task{'s' if len(tasks) != 1 else ''} in P{room+1}.")

    def _move_humans(self):
        for room, route in enumerate(self.walk_routes):
            phase = self.walk_indices[room]  # 0 not begun; 1 outbound; 2 return; 3 done
            if self.t < self.walk_starts[room] or phase == 3:
                continue
            if phase == 0:
                self.walk_indices[room] = phase = 1
                self._log(f"Patient P{room+1} gets up for a corridor walk.")
            target = (10, 7) if phase == 1 else bed_point(room)
            blocked = self.occupied(except_patient=room) | {self.robot}
            current = self.patients[room]
            # Wait to one side while care staff or the robot leave the room.
            # Holding remains physical navigation, rather than teleportation.
            care_inside = any(room_of(p) == room for p in [self.robot, *self.nurses])
            door = (CENTERS[room], 4 if room < 3 else 8)
            if phase == 2 and care_inside and (room_of(current) != room or current == door):
                target = (CENTERS[room]+1, 5 if room < 3 else 7)
            if current == target:
                if phase == 1:
                    self.walk_indices[room] = 2
                elif phase == 2 and current == bed_point(room):
                    self.walk_indices[room] = 3
                    self._log(f"Patient P{room+1} returns to bed.")
                continue
            path = shortest_path(current, target, blocked, human=True)
            if len(path) > 1:
                self.patients[room] = path[1]
                self.awake_until[room] = self.t+12
                self.metrics["patient_moves"] += 1
        for nurse in range(2):
            urgent = [task for task in self.pending() if task.kind == 3 and task.owner == nurse+1]
            if urgent:
                goal = service_point(min(urgent, key=lambda task: task.deadline).room)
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
            door_rooms = [task.room for task in self.pending() if task.kind == 3 and task.owner != nurse+1]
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
                if room is not None and urgent:
                    self._complete_room(room, f"Nurse {nurse+1}")
                continue
            blocked = self.occupied(except_nurse=nurse) | {self.robot}
            route = static_path(current, goal)
            if len(route) > 1 and route[1] in blocked:
                route = shortest_path(current, goal, blocked)
            if len(route) > 1:
                next_cell = route[1]
                old_room, new_room = room_of(current), room_of(next_cell)
                self.nurses[nurse] = next_cell
                self.metrics["nurse_moves"] += 1
                self.metrics["nurse_cost"] += 0.045
                if old_room is None and new_room is not None:
                    self._entry(new_room, f"Nurse {nurse+1}")

    def step(self, action):
        if not self.tasks or self.t >= self.cfg.horizon:
            raise RuntimeError("Call reset before a new episode")
        if not self.action_space.contains(action):
            raise ValueError("Action must be 0..5")
        before_p, before_n = self.metrics["patient_cost"], self.metrics["nurse_cost"]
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
                    if self.quiet and not self.exception_holds(target_room):
                        self.violated = True
                        self.metrics["forbidden_entries"] += 1
                    self._entry(target_room, "Robot")
                self.robot = destination
                self.metrics["robot_moves"] += 1
                self.metrics["nurse_cost"] += 0.055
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
                    self.metrics["patient_cost"] += 6.0
                    self.metrics["nurse_cost"] += 3.0
                elif task.kind == 3:
                    self.metrics["urgent_misses"] += 1
                    self.metrics["patient_cost"] += 100.0
                    self.metrics["nurse_cost"] += 100.0
                self._log(f"P{task.room+1}: {KINDS[task.kind]} request passes its deadline.")
            if task.kind == 2 and task.missed:
                self.metrics["patient_cost"] += 0.28
                self.metrics["nurse_cost"] += 0.12
            if task.kind == 1:
                self.metrics["nurse_cost"] += 0.003
        if self.quiet:
            count = sum(until > self.t for until in self.care_awake_until)
            self.metrics["care_awake_ticks"] += count
            self.metrics["patient_cost"] += 0.03*count
        self.t += 1
        if self.t == self.cfg.quiet_end:
            self._log("Morning begins. Quiet-hours entry restriction ends.")
        self._announce_requests()
        terminated = self.t == self.cfg.horizon
        if terminated:
            unfinished = [task for task in self.tasks if task.completed_at < 0]
            self.metrics["unserved"] = float(len(unfinished))
            for task in unfinished:
                self.metrics["patient_cost"] += {1: 0.1, 2: 15., 3: 100.}[task.kind]
                self.metrics["nurse_cost"] += {1: 1.5, 2: 8., 3: 100.}[task.kind]
            self._log("Episode complete.")
        p = self.metrics["patient_cost"] - before_p
        n = self.metrics["nurse_cost"] - before_n
        reward = -self.cfg.patient_weight*p-(1-self.cfg.patient_weight)*n
        info = self._info()
        info["entry_denied"] = denied
        return self._observation(), float(reward), terminated, False, info

    def _observation(self):
        tasks = np.zeros((MAX_TASKS, 9), dtype=np.int32)
        for i, task in enumerate(self.tasks):
            tasks[i] = [1, task.room, task.kind, task.release, task.deadline,
                        int(task.completed_at >= 0), max(0, task.completed_at+1),
                        int(task.missed), task.owner]
        patients = np.array([[*self.patients[r], max(0, self.awake_until[r]-self.t),
                              self.walk_indices[r], self.walk_starts[r],
                              max(0, self.care_awake_until[r]-self.t)] for r in range(6)], dtype=np.int32)
        return {"clock": np.array([self.t, int(self.quiet), int(self.relaxed_night)], dtype=np.int64),
                "robot": np.array(self.robot, dtype=np.int64), "tasks": tasks,
                "patients": patients, "nurses": np.array(self.nurses, dtype=np.int32),
                "contract": np.array([int(self.meaning[1]), self.theta], dtype=np.float32)}

    def _info(self):
        return {"metrics": dict(self.metrics), "whole_night_compliant": not self.violated,
                "meaning": self.meaning, "theta": self.theta, "relaxed_night": self.relaxed_night}

    def snapshot(self, label=None):
        return {"tick": self.t, "quiet_end": self.cfg.quiet_end, "horizon": self.cfg.horizon,
                "meaning": self.meaning, "theta": self.theta, "relaxed_night": self.relaxed_night,
                "robot": list(self.robot), "target_room": self.target_room,
                "patients": [list(p) for p in self.patients], "nurses": [list(p) for p in self.nurses],
                "awake_until": list(self.awake_until), "metrics": dict(self.metrics),
                "tasks": [asdict(task) for task in self.tasks], "logs": list(self.logs[-4:]),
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
    Nurses handle fixed urgent assignments. Robot service may bundle an urgent
    request if already in that room. This controller is a heuristic, not RL.
    """
    current_room = room_of(env.robot)
    yield_to = doorway_yield(env.robot, env.occupied())
    if yield_to is not None:
        delta = yield_to[0]-env.robot[0], yield_to[1]-env.robot[1]
        return next(action for action, change in DELTAS.items() if delta == change)
    if current_room is not None and env.robot == service_point(current_room) and env.pending(current_room):
        env.target_room = current_room
        return SERVICE
    candidates = []
    for task in env.pending():
        if task.kind == 3 or task.kind not in kinds:  # urgent staff workflow is fixed
            continue
        if current_room != task.room and not env.entry_allowed(task.room):
            continue
        if any(other.kind == 3 and other.room == task.room for other in env.pending()):
            continue  # leave the doorway available for the responding nurse
        if current_room != task.room and any(room_of(nurse) == task.room for nurse in env.nurses):
            continue  # let staff exit before queuing at this room's doorway
        patient = env.patients[task.room]
        if current_room != task.room and room_of(patient) == task.room and patient != bed_point(task.room):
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
    route = static_path(env.robot, goal)
    if len(route) > 1 and route[1] in env.occupied():
        route = shortest_path(env.robot, goal, env.occupied())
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
    d.text((40, 101), "Six rooms  /  one service robot  /  two nurses  /  moving patients", font=font(15), fill=muted)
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
    d.text((ox+3*tile, oy+6*tile+4), "WARD CORRIDOR", font=font(11, True), fill="#a3b2c1")

    pending = [task for task in s["tasks"] if task["release"] <= s["tick"] and task["completed_at"] < 0]
    for r, cx in enumerate(CENTERS):
        top = 1 if r < 3 else 8
        in_bed = tuple(s["patients"][r]) == bed_point(r)
        sleeping = s["tick"] < s["quiet_end"] and s["awake_until"][r] <= s["tick"] and in_bed
        fill = "#edf0fc" if sleeping else "#fff7e9"
        bounds = box(cx-2, top, cx+3, top+4)
        d.rounded_rectangle(bounds, radius=9, fill=fill, outline="#b9c6d6", width=2)
        if s["target_room"] == r:
            d.rounded_rectangle(bounds, radius=9, outline=purple, width=3)
        x0,y0,_,_ = bounds
        status = "ASLEEP" if sleeping else ("WALKING" if not in_bed else "AWAKE")
        d.text((x0+10,y0+8), f"P{r+1}  {status}", font=font(12,True), fill=ink)
        # A real doorway is the only connected route through each room wall.
        door_y = 5 if r < 3 else 8
        d.line((ox+cx*tile+3, oy+door_y*tile, ox+(cx+1)*tile-3, oy+door_y*tile), fill="#99b2bd", width=6)
        bx, by = xy(bed_point(r))
        d.rounded_rectangle((bx-17,by-20,bx+17,by+22),radius=5,fill="#aebed7",outline="#8ca1bd")
        d.rounded_rectangle((bx-12,by-15,bx+12,by-5),radius=3,fill="white")
        d.rounded_rectangle((bx-13,by-2,bx+13,by+16),radius=3,fill="#8ea2c8")
        if in_bed:
            d.ellipse((bx-7,by-15,bx+7,by-1),fill="#edc7a7")
            if sleeping:
                d.text((bx-24,by-27), "z", font=font(12,True),fill=purple)
        room_tasks = [task for task in pending if task["room"] == r]
        counts = [(k, sum(task["kind"] == k for task in room_tasks)) for k in (1,2,3)]
        chip_x, chip_y = x0+10, y0+111
        for kind, count in counts:
            if count:
                color = {1:"#8c9db3",2:"#e4a12d",3:"#df6670"}[kind]
                text = f"{('R','T','!')[kind-1]} {count}"
                d.rounded_rectangle((chip_x,chip_y,chip_x+43,chip_y+20),radius=7,fill=color)
                d.text((chip_x+7,chip_y+2),text,font=font(11,True),fill="white")
                chip_x += 47
        if not room_tasks:
            d.text((x0+10,chip_y+2), "No requests due",font=font(10),fill=muted)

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
        if tuple(p) != bed_point(r):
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
    d.text((px,161),"ACTIVE CONTRACT",font=font(11,True),fill=muted)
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
    d.text((px,565),"Lower costs are better.",font=font(12),fill=muted)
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