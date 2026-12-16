# Bargaining over hospital quiet hours

[Settings](#hospital-scenario-and-settings) · [Costs](#how-patient-and-nursing-costs-are-calculated) · [Norms](#how-we-encode-and-evaluate-the-norms) · [Evaluators](#what-each-evaluator-solves) · [Results](#example-results) · [Run the demo](#running-the-demo)

## About this demo

P1 is willing to have their vitals checked during quiet hours. P2 shares the room and wants to sleep. **Can a visit that helps P1 leave P2 worse off?** Operator 1 represents the six patients, including both roommates. Operator 2 runs the nursing unit, with one robot and two nurses.

The two LLMs bargain over $\varphi=(m,\theta)$. The meaning $m$ specifies when a visit is justified. The threshold $\theta$ is the minimum probability of a whole night without a forbidden entry. Each evaluator solves linear programs (LPs) to check a proposal. The demo can check all nine candidates without an LLM.

## Hospital scenario and settings

The default layout pairs P1 with P2, P3 with P4, and P5 with P6. Every patient has their own bed, care needs, requests, sleep state, wakeups and costs. The same six patients can occupy six single rooms or two three-bed rooms. P3 and P5 take scheduled walks.

![Robot completing P1's vitals in room 1. The log shows that P2 woke up too.](ward.png)

*Tick 12 of schedule 8. The robot entered at tick 9 and completed one task at tick 11. Two patients woke up. Costs in the image are still accumulating.*

### Matched roommate example

Run `python -m hospital.roommates`. P1 requests time-sensitive vitals released at tick 7 and due by tick 39. The others defer nonurgent care. The table compares the **first 45 ticks**, just before the first urgent call, under $(m_1,1)$. The same needs arrive in every run.

| Beds per room | Unit decision | P1 service tick | P1 cost | P2 cost | P3 cost | Roommate wakeups |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Robot | 11 | 0.69 | 0 | 0 | 0 |
| 2 | Robot | 11 | 0.69 | 2.76 | 0 | 1 |
| 3 | Robot | 11 | 0.69 | 2.76 | 0.69 | 2 |
| 2 | Nurses | 12 | 0.69 | 2.76 | 0 | 1 |
| 2 | Hold | Pending | 7.68 | 0 | 0 | 0 |

In the two-bed room, sending the robot reduces P1's cost by 6.99 and raises P2's by 2.76 compared with waiting. The total patient cost falls. **The patient operator's cap does not guarantee that each individual patient benefits.** Willingness to receive one's own care gives no permission to provide the roommate's deferred care.

### Full-night bargaining experiment

| Setting | Value in `python -m hospital.bargaining` |
|---|---|
| Episode | 260 ticks. Quiet hours cover ticks 0–139. Morning starts at tick 140. |
| Decisions | At tick 0 for ticks 0–69 and at tick 70 for ticks 70–139 |
| Task schedules | Seeds 0–7, each with probability $p(d)=1/8$. The full schedule $d$ is visible at reset. |
| Initial norm | $\varphi_0=(m_2,1)$, urgent requests only, with probability 1 |
| Proposed norms | Three meanings and $\theta\in\{1,0.9,0.75\}$ give nine candidates including $\varphi_0$. |
| Conjecture weights | $\omega_1=1$ and $\omega_2=1$ for both evaluators |
| Expected cost caps | $\alpha_1=100$ for patients and $\alpha_2=65$ for nursing |
| Hard constraint | Probability 1 of meeting every urgent deadline |

Each schedule generates **14 care needs** before either operator acts. A need is pending from release until completion. A patient can defer a request, but the pending need still incurs waiting, deadline and terminal costs.

| Care need | Count | Release and deadline ticks |
|---|---:|---|
| Routine | 8 | One per patient at 0, then one at 32 and one at 74. All have deadline 250. |
| Time-sensitive | 4 | (8, 40), (38, 72), (69, 107), (98, 135). Each pair shifts together by a random integer from −3 to 3. |
| Urgent | 2 | (46, 86) and (96, 136). Each has an assigned nurse. |

## What each operator can do

### Operator 1 — patients

At ticks 0 and 70 the patient policy chooses a vector of six instructions, one for each patient, covering pending and newly arriving needs in that window. A patient can wait (`0`), request time-sensitive care only (`1`), or also request routine care (`2`). P1, P3 and P5 accept routine visits at night. P2, P4 and P6 prefer sleep and allow only explicit time-sensitive requests. Urgent needs always trigger a call.

| Policy action ID | P1 | P2 | P3 | P4 | P5 | P6 |
|---|---:|---:|---:|---:|---:|---:|
| 0 — defer nonurgent care | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 — request time-sensitive care | 1 | 1 | 1 | 1 | 1 | 1 |
| 2 — only patients open to routine visits request care | 2 | 0 | 2 | 0 | 2 | 0 |
| 3 — request all care consistent with preferences | 2 | 1 | 2 | 1 | 2 | 1 |

The LP searches these four profiles by default. Supply `profiles=` to `HospitalEvaluator` to test other six-person decisions. For example, `(1,0,0,0,0,0)` isolates P1's request. `WardConfig.routine_at_night` sets individual willingness. The operator cannot override it.

### Operator 2 — nursing unit

The unit policy chooses how to handle nonurgent requests in each window. The dispatcher controls movement and service for all three agents.

| Policy action ID | Robot | Nurses |
|---|---|---|
| 0 — `hold` | Wait or return to the dock | Respond to urgent calls and otherwise patrol |
| 1 — `robot` | Handle requested routine and time-sensitive care | Respond to urgent calls and otherwise patrol |
| 2 — `nurses` | Wait or return to the dock | Handle all three kinds of care, with urgent calls first |

Nurse 1 covers odd-numbered rooms for elective visits and Nurse 2 covers even-numbered rooms. Urgent calls have an assigned nurse regardless of room. **The robot can never complete urgent or emergency care**, even during manual service or a visit with multiple tasks. This is a fixed capability constraint. A visit can bundle only requested tasks assigned to the provider. At tick 140 all deferred nonurgent needs become requests and the robot resumes service.

The operator policies can randomize based on the schedule and previous joint action. Within each window, the dispatcher handles routing. Changing the norm never changes a provider's capabilities.

## How patient and nursing costs are calculated

All costs are synthetic. Lower cost is better. For patient $k$, the factor $s_k$ scales only sleep disturbance. The example assigns $s_k=0.25$ to P1, P3 and P5 and $s_k=1$ to P2, P4 and P6. These are configurable assumptions (`WardConfig.sleep_weights`), independent of the patient's current request.

| Event count | Patient cost per event | Nursing cost per event |
|---|---:|---:|
| $E_k$ — entry by a nurse or robot while patient $k$ is in bed during quiet hours | $0.40s_k$ | 0 |
| $W_k$ — entry wakes patient $k$ | $2s_k$ | 0 |
| $A_k$ — one quiet tick awake because of care | $0.03s_k$ | 0 |
| $M_r$, $M_n$ — one robot move or one nurse move | 0 | 0.055, 0.045 |
| $S_r$, $S_n$ — one robot or nurse service that completes tasks | 0 | 0.45, 0.90 |
| $K$ — one completed task, including each task in a batch | 0 | 0.15 |
| $Q$ — one routine task pending for one tick | 0 | 0.003 |
| $D_t$ — missed time-sensitive deadline, once per task | 6 | 3 |
| $L_t$ — one overdue time-sensitive task pending for one tick | 0.28 | 0.12 |
| $D_u$ — missed urgent deadline, once per task | 100 | 100 |
| $U_r,U_t,U_u$ — unfinished routine, time-sensitive or urgent task at termination | 0.10, 15, 100 | 1.50, 8, 100 |

For patient $k$, count missed deadlines, overdue ticks and unfinished tasks on that patient's needs only. For provider $a$, count moves and service on that provider and assign queue and delay costs to the responsible provider. The robot carries the nonurgent backlog unless a nurse is assigned. Urgent tasks stay with their assigned nurse.

```math
\begin{aligned}
C_{P_k}={}&s_k(0.40E_k+2W_k+0.03A_k)\\
          &+6D_t+0.28L_t+100D_u+0.10U_r+15U_t+100U_u,\\
C_a={}&c_a M_a+f_a S_a+0.15K+0.003Q\\
      &+3D_t+0.12L_t+100D_u+1.50U_r+8U_t+100U_u.
\end{aligned}
```

The move and service coefficients $(c_a,f_a)$ are $(0.055,0.45)$ for the robot and $(0.045,0.90)$ for either nurse. Serving one task costs **0.60 by robot or 1.05 by nurse** before travel. Travel and queue costs can change which assignment is cheapest overall.

An entry starts or extends a 12-tick care-awake interval for each resident in bed. Overlapping intervals count once per patient per tick. A **roommate wakeup** counts a sleeper woken by a visit for someone else when the arriving provider has no requested task for that sleeper. It is a diagnostic. The patient's own disturbance cost already includes the wakeup.

The simulator checks deadlines after service. A time-sensitive task still pending at its deadline incurs the first late-tick charge as well as the miss charge. Terminal charges are additional. In the example, waiting through tick 44 costs P1 $6+6(0.28)=7.68$. A visit that wakes P2 for 12 quiet ticks costs P2 $0.40+2+12(0.03)=2.76$.

The LP aggregates the nine costs with internal weights that default to 1 for every agent. `patient_weights` follows P1–P6 and `unit_weights` follows the robot, Nurse 1 and Nurse 2. These weights are separate from $\omega$.

```math
C_1=\sum_{k=1}^6 w_{1k}C_{P_k},\qquad
C_2=w_{2R}C_R+w_{2N_1}C_{N_1}+w_{2N_2}C_{N_2}.
```

For policies $x_1,x_2$, each evaluator checks the **expected full-night cost**

```math
J_i(x_1,x_2)=\sum_d p(d)\,\mathbb{E}_{x_1,x_2}[C_i\mid d].
```

The expectation includes policy randomization. A single night may cost more than $\alpha_i$. The cap applies to $J_i$.

## How we encode and evaluate the norms

### Quiet hours and urgent deadlines

The code uses **probabilistic linear temporal logic (PLTL)**, as in the road demo. It implements two specific monitors and has no general PCTL solver. $G$ means “at every tick of the episode.” The two probability checks are

```math
\begin{aligned}
\Pr\!\left[G\big((\mathrm{quiet}\land\neg m)\to
                       \neg\mathrm{enter\_room}\big)\right]&\ge\theta,\\
\Pr\!\left[G\neg\mathrm{urgent\_miss}\right]&\ge1.
\end{aligned}
```

The default `quiet_scope="room"` counts successful entries by the robot **and both nurses**. With `quiet_scope="robot"` only robot entries affect this formula. Either way, nurse visits can wake roommates. The second formula excludes any policy with positive probability of missing an urgent deadline, even if both expected costs are below their caps.

### The two ways to modify the quiet-hours norm

**Change the meaning $m$.** The monitor checks the pending requests in the room at the moment a provider enters. A deferred need by itself does not justify entry.

| Meaning | Requests that justify entry |
|---|---|
| $m_2$ (`m2`), initial | A pending urgent request |
| $m_1$ (`m1`) | A pending urgent request or a pending time-sensitive request with deadline before tick 140 |
| $m_0$ (`m0`) | Any pending request |

**Change the threshold $\theta$.** For example, $\theta=0.9$ requires at least 90% probability of **zero forbidden entries throughout the night**. A second forbidden entry on the same night leaves that night in violation. The solver accepts any $\theta\in[0,1]$.

### From a temporal formula to an LP constraint

Let $x(s,a)$ be the joint occupation measure, the expected number of times joint action $a$ is taken in state $s$. The default four patient profiles and three unit assignments give 12 joint actions at each of two decisions. Eight schedules give 1,152 complete paths, 104 decision states and 1,248 state-action edges. The LP disables the simulator’s stochastic doorway shield and tracks actual entries.

The monitor remembers a violation through the end of the night. On a terminal edge, $q_m$ is 1 if the whole night satisfies the selected meaning and 0 otherwise. Similarly, $q_u$ is 1 if every urgent deadline was met. Both vectors are zero on earlier edges. Each path reaches exactly one terminal edge, so the feasible set is

```math
\mathcal F(\varphi)=\left\{x\ge0:
 A_{\mathrm{flow}}x=b_{\mathrm{flow}}(p),\quad
 q_m^\top x\ge\theta,\quad q_u^\top x\ge1\right\}.
```

The flow equations give schedule $d$ initial mass $p(d)$ and conserve probability at each subsequent decision. The LP is exact for this finite set of observed schedules and the two dispatch decisions. Unseen arrivals and tick-by-tick routing decisions are outside the model.

## What each evaluator solves

The LLMs exchange only $(m,\theta)$. For a fixed proposal, each evaluator first computes a conjecture about the other operator, then finds its own cheapest feasible response. The host checks the returned policies together.

| Stage | Policies used | Objective | Cost check |
|---|---|---|---|
| Conjecture for each evaluator | Joint plan | Minimize $\omega_1\mathbb E[C_1]+\omega_2\mathbb E[C_2]$ under that evaluator's beliefs | Neither cap |
| Patient evaluator $(O1)$ | $(x_1,\widehat x_2)$ | Minimize $J_1$ with $\widehat x_2$ fixed | $J_1\le\alpha_1$ |
| Nursing evaluator $(O2)$ | $(\widehat x_1,x_2)$ | Minimize $J_2$ with $\widehat x_1$ fixed | $J_2\le\alpha_2$ |
| Host | $(x_1^*,x_2^*)$ | Evaluate the returned pair with no further optimization | Both caps |

### 1. Computing the conjectures

For evaluator $i$, let $b_{ij}(d)$ be its belief about the probability of schedule $d$ when computing operator $j$'s cost. Both costs come from the same task queue, so the demo uses **one shared distribution** $b_{i1}=b_{i2}=p$. Each evaluator solves

```math
\min_{x\in\mathcal F(\varphi)}
\quad \omega_1\sum_d b_{i1}(d)\,\mathbb E_x[C_1\mid d]
     +\omega_2\sum_d b_{i2}(d)\,\mathbb E_x[C_2\mid d].
```

The default $\omega=(1,1)$ gives the objective $J_1+J_2$. The weights apply only to this LP. The simulator's `patient_weight=0.5` combines the two costs into a Gymnasium reward. The LP reads the two costs separately.

Each evaluator needs a model of both costs and a belief for each expectation. The other operator can keep its own belief and cap private. To change a belief, the code weights each cost by $b_{ij}(d)/p(d)$ because $x$ already includes $p(d)$. All modeled schedules must have positive $p(d)$. The probability constraints, conditional costs and final pair check always use $p$.

`solve_conjecture` normalizes the joint action masses in each state and takes the other operator's marginal policy. Evaluator 1 keeps $\widehat x_2$ and evaluator 2 keeps $\widehat x_1$. Both preserve randomization and use action 0 in states with zero occupation. The joint LP can correlate actions, so executing its marginals independently can change the result.

### 2. Solving the conditional LPs

Let $X(x_1,x_2)$ denote the joint occupation measure induced by two policies. Here $x_i$ is operator $i$’s policy.

```math
\begin{aligned}
(O1)\quad x_1^*&\in\arg\min_{x_1}J_1(x_1,\widehat x_2)
  &&\text{s.t. }X(x_1,\widehat x_2)\in\mathcal F(\varphi),\\
(O2)\quad x_2^*&\in\arg\min_{x_2}J_2(\widehat x_1,x_2)
  &&\text{s.t. }X(\widehat x_1,x_2)\in\mathcal F(\varphi).
\end{aligned}
```

Fixing the other policy makes the joint flow linear in the responding operator's occupation measure. Each evaluator compares its minimum cost with its own cap **after solving**. If even the minimum exceeds $\alpha_i$, no response to that conjecture meets the cap.

| Private status | Meaning |
|---|---|
| `infeasible` | The conjecture or conditional LP has no feasible solution. |
| `cost_cap_exceeded` | A feasible response exists, but its minimum cost exceeds the operator's cap. |
| `optimal` | The minimum meets the cap. The host retains the policy. |

### 3. Checking the returned pair

If both private checks pass, the host computes the flow when each operator independently samples its action from its own returned policy. The host accepts only if

```math
X(x_1^*,x_2^*)\in\mathcal F(\varphi),\qquad
J_1(x_1^*,x_2^*)\le\alpha_1,\qquad J_2(x_1^*,x_2^*)\le\alpha_2.
```

**Why check again?** Each operator optimized against a conjecture. Its counterpart can return a different policy. A failed pair check rejects that pair and leaves open whether another feasible pair exists.

## Example results

With three two-bed rooms, room-wide monitoring, eight schedules, $\omega=(1,1)$ and caps $(100,65)$, seven of nine candidates pass. The first two cost columns use conjectures. The remaining values describe the returned policies together. A dash means a private check failed.

| $m$ | $\theta$ | $(O1)$ | $(O2)$ | Pair $J_1$ | Pair $J_2$ | Pair $\Pr(G)$ | Expected roommate wakeups | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| $m_2$ | 1.00 | 114.585 | 66.004 | — | — | — | — | Both over cap |
| $m_2$ | 0.90 | 103.855 | 61.132 | — | — | — | — | Patients over cap |
| $m_2$ | 0.75 | 88.694 | 54.243 | 88.694 | 54.243 | 0.75 | 2.75 | Pass |
| $m_1$ | 1.00, 0.90, 0.75 | 18.584 | 23.412 | 18.901 | 23.412 | 1.00 | 5.25 | All pass |
| $m_0$ | 1.00, 0.90, 0.75 | 18.584 | 23.412 | 18.901 | 23.412 | 1.00 | 5.25 | All pass |

**A tradeoff.** Moving from $(m_2,0.75)$ to $(m_1,1)$ lowers both expected operator costs but increases expected roommate wakeups from 2.75 to 5.25. The second norm allows time-sensitive visits even though it has a stricter probability threshold.

**A failed pair check.** For $(m_1,1)$, set $\alpha_1=18.7$ and keep $\alpha_2=65$. The patient evaluator sees $18.584\le18.7$ against its conjecture. The returned pair costs patients $18.901>18.7$, so the host returns `pair_rejection`.

## Running the demo

Run from the repository root with Python 3.12.

```sh
python -m pip install -r hospital/requirements.txt
python -m unittest discover -s hospital -t .
python -m hospital.bargaining
```

Use `python -m hospital.bargaining --beds 3` for three-bed rooms, `--beds 1` for private rooms, or `--scope robot` to recover the earlier robot-only entry monitor. `python -m hospital.demo --beds 2 --human` displays the fixed-dispatch simulation.

Keep the resulting table on the host. Give each LLM only its own query function.

```python
from hospital.bargaining import BargainingSession
from hospital.lp import HospitalEvaluator

model = HospitalEvaluator(seeds=range(8))
host = BargainingSession(model, alpha1=100, alpha2=65)
query_patient = host.private_tool("patient")
query_nurse = host.private_tool("nurse")

offer = {"meaning": "m1", "theta": 1.0}
patient_feedback = query_patient(**offer)
nurse_feedback = query_nurse(**offer)

# On the host, once both negotiators choose the same offer
result = host.finalize(**offer)
if result["accept"]:
    x1, x2 = result["x1"], result["x2"]
    outcomes = result["pair"]["agents"]  # Individual costs and wakeups for the host
else:
    print(result["status"])  # conditional_rejection or pair_rejection
```

Each query returns `conditional_accept`, `status`, `reason`, `minimum_cost`, `cap`, `slack` (cap minus minimum cost) and `probability` for the conditional pair. To limit negotiation to the demo grid, check offers against `hospital.quiet_hours.NORMS`. Record disagreement separately from an accepted norm.

<details>
<summary>Example with different beliefs about task schedules</summary>

The entries follow the seed order. The patient evaluator changes $b_{12}$ and the nursing evaluator changes $b_{21}$. All other beliefs default to $p$.

```python
from hospital.bargaining import BargainingSession
from hospital.lp import HospitalEvaluator

model = HospitalEvaluator(seeds=[0, 1], probabilities=[0.3, 0.7])
host = BargainingSession(
    model, alpha1=100, alpha2=65,
    patient_view={"nurse_belief": [0.4, 0.6], "omega": (1, 1)},
    nurse_view={"patient_belief": [0.5, 0.5], "omega": (1, 1)},
)
```

</details>

## Model files

| File | What it does |
|---|---|
| [hospital_2d.py](hospital_2d.py) | Generates schedules and simulates movement, service, entry events and costs. |
| [lp_model.py](lp_model.py) | Enumerates paths and builds flow, cost and probability rows. |
| [lp.py](lp.py) | Encodes $\varphi$ and solves the conjecture LP. |
| [evaluator.py](../evaluator.py) | Implements `solve_o1`, `solve_o2` and `evaluate_pair` for both domains. |
| [bargaining.py](bargaining.py) | Binds private queries, checks returned policies and runs the nine-candidate demo. |
| [roommates.py](roommates.py) | Replays the same vitals request with one, two and three beds per room. |
| [test_roommates.py](test_roommates.py) | Checks patient requests, provider eligibility, task persistence and individual costs. |
| [test_lp.py](test_lp.py) | Tests the monitors, cost expectations, randomized policies and pair rejection. |

<details>
<summary>Earlier fixed-dispatch simulation and norm modification cost</summary>

`python -m hospital.quiet_hours` runs a separate baseline. `python -m hospital.demo --help` lists visualization options. This baseline samples whether to enforce the doorway shield for the entire night. It compares mean cost savings against disagreement $\varphi_0=(m_2,1)$ on matched schedules.

```math
h(\varphi)=\gamma\left[s(m)+160(1-\theta)^2\right],\qquad
s(m_2)=0,\quad s(m_1)=18,\quad s(m_0)=32.
```

Operator $i$ accepts if $\bar C_i(\varphi_0)-\bar C_i(\varphi)\ge\beta_i h(\varphi)$. The defaults are $\gamma=1$, $\beta_1=\beta_2=0.5$ and seeds 0–31. **The LP demo uses expected cost caps and excludes this norm modification cost.**

```python
from hospital.quiet_hours import make_evaluator

check = make_evaluator(seeds=range(32), gamma=1)
offer = {"meaning": "m1", "theta": 1.0}
patient = check("patient", **offer)
nurse = check("nurse", **offer)
agreed = patient["accept"] and nurse["accept"]
```

</details>
