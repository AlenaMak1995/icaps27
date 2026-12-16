# Bargaining over hospital quiet hours

[Settings](#hospital-scenario-and-settings) · [Costs](#how-patient-and-nursing-costs-are-calculated) · [Norms](#how-we-encode-and-evaluate-the-norms) · [Evaluators](#what-each-evaluator-solves) · [Results](#example-results) · [Run the demo](#running-the-demo)

## About this demo

Should the robot enter a sleeping patient's room for a task that will be late by morning? Operator 1 represents patients. Operator 2 represents nursing staff. Both want timely care, but a visit can wake a patient and waiting can increase the nursing workload.

In a negotiation, the two LLMs propose a shared norm $\varphi=(m,\theta)$. The **meaning** $m$ determines which requests justify robot entry during quiet hours. The **threshold** $\theta$ sets the minimum probability of a whole night with no forbidden robot entry. The evaluators solve linear programs (LPs) for each proposal. The demo checks all nine proposals without calling an LLM.

## Hospital scenario and settings

One robot and two nurses serve six patients in six rooms. The robot moves one grid cell at a time, waits or services a room. Nurses respond to urgent requests and otherwise patrol the corridor. Two patients take scheduled walks. Everyone shares the same corridors and doorways.

![Initial ward at tick 0 with six routine requests, the robot at its dock and two nurses in the corridor](ward.png)

*Initial state for seed 0 in the fixed-dispatch simulator. The LP disables the doorway shield so it can measure violations under each policy.*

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

Each schedule has **14 requests**. A request is pending from its release until completion.

| Request | Count | Release and deadline ticks |
|---|---:|---|
| Routine | 8 | One per room at 0, then one at 32 and one at 74. All have deadline 250. |
| Time-sensitive | 4 | (8, 40), (38, 72), (69, 107), (98, 135). Each pair shifts together by a random integer from −3 to 3. |
| Urgent | 2 | (46, 86) and (96, 136). Each has an assigned nurse. |

## What each operator can do

At each decision, each operator chooses which requests may **start a robot trip**. A policy can randomize and can use the schedule and the previous joint action.

| Operator | Action 0 | Action 1 | Cost to minimize |
|---|---|---|---|
| 1, patients | Defer routine dispatch | Allow routine dispatch | $J_1$ for sleep disturbance and delayed care |
| 2, nursing | Defer time-sensitive dispatch | Allow time-sensitive dispatch | $J_2$ for travel, service, queueing and delayed care |

The dispatcher prioritizes eligible time-sensitive requests by deadline, then routine requests by distance. At service, the robot completes **all pending requests in that room**. From tick 140, both kinds may start trips automatically. Urgent staff response stays active under every norm.

**Example.** A room has one routine request and one time-sensitive request with deadline 72. If the operators choose $(0,1)$, the time-sensitive request can start a trip. The robot can complete both requests in one visit. With no urgent request, the visit satisfies the time-sensitive meaning $m_1$ and violates the urgent-only meaning $m_2$.

## How patient and nursing costs are calculated

For one complete night, the simulator adds up the following event costs in synthetic model units. Lower cost is better.

| Event count | Patient cost per event | Nursing cost per event |
|---|---:|---:|
| $E$ — quiet-hours room entry by the robot or a nurse | 0.40 | 0 |
| $W$ — entry wakes a sleeping patient in bed | 2 | 0 |
| $A$ — one patient awake for one quiet tick because of care | 0.03 | 0 |
| $M_r$, $M_n$ — one robot move or one nurse move | 0 | 0.055, 0.045 |
| $S_r$, $S_n$ — one robot or nurse service that completes tasks | 0 | 0.45, 0.90 |
| $K$ — one completed task, including each task in a batch | 0 | 0.15 |
| $Q$ — one routine task pending for one tick | 0 | 0.003 |
| $D_t$ — missed time-sensitive deadline, once per task | 6 | 3 |
| $L_t$ — one overdue time-sensitive task pending for one tick | 0.28 | 0.12 |
| $D_u$ — missed urgent deadline, once per task | 100 | 100 |
| $U_r,U_t,U_u$ — unfinished routine, time-sensitive or urgent task at termination | 0.10, 15, 100 | 1.50, 8, 100 |

The full-night costs are

```math
\begin{aligned}
C_1={}&0.40E+2W+0.03A+6D_t+0.28L_t+100D_u\\
      &+0.10U_r+15U_t+100U_u,\\
C_2={}&0.055M_r+0.045M_n+0.45S_r+0.90S_n+0.15K\\
      &+0.003Q+3D_t+0.12L_t+100D_u\\
      &+1.50U_r+8U_t+100U_u.
\end{aligned}
```

Each quiet-hours entry starts or extends a 12-tick care-awake interval. Overlapping intervals count once per patient per tick. The simulator checks deadlines after service. An urgent or time-sensitive task still pending at its deadline incurs the miss charge. The first late-tick charge for a time-sensitive task applies on that same tick. Terminal charges are additional.

**Example.** A visit that wakes one patient for 12 quiet ticks adds $0.40+2+12(0.03)=2.76$ to $C_1$. If the robot completes two tasks together, service adds $0.45+2(0.15)=0.75$ to $C_2$, plus travel costs.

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

The first formula applies to successful **robot** entries. A nurse entering during quiet hours can increase $C_1$ without violating this norm. The second formula excludes any policy with positive probability of missing an urgent deadline, even if both expected costs are below their caps.

### The two ways to modify the quiet-hours norm

**Change the meaning $m$.** The monitor checks the pending requests in the room at the moment the robot enters.

| Meaning | Requests that justify entry |
|---|---|
| $m_2$ (`m2`), initial | A pending urgent request |
| $m_1$ (`m1`) | A pending urgent request or a pending time-sensitive request with deadline before tick 140 |
| $m_0$ (`m0`) | Any pending request |

**Change the threshold $\theta$.** For example, $\theta=0.9$ requires at least 90% probability of **zero forbidden entries throughout the night**. A second forbidden entry on the same night leaves that night in violation. The solver accepts any $\theta\in[0,1]$.

### From a temporal formula to an LP constraint

Let $x(s,a)$ be the joint occupation measure, the expected number of times joint action $a$ is taken in state $s$. Each schedule has four possible joint actions at each of two decisions, giving 16 complete paths. The eight schedules give 128 paths, 40 decision states and 160 state-action edges.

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

With the eight schedules, $\omega=(1,1)$ and caps $(100,65)$, seven of nine candidates pass. The first two cost columns use the conjectures. The next two use the returned policies together. A dash means that a private check failed, so the host skipped the pair check.

| $m$ | $\theta$ | $(O1)$ | $(O2)$ | Pair $J_1$ | Pair $J_2$ | Pair $\Pr(G)$ | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| $m_2$ | 1.00 | 123.810 | 74.597 | — | — | — | Both over cap |
| $m_2$ | 0.90 | 112.014 | 69.291 | — | — | — | Both over cap |
| $m_2$ | 0.75 | 95.230 | 61.455 | 95.230 | 61.455 | 0.75 | Pass |
| $m_1$ | 1.00 | 15.810 | 26.086 | 15.810 | 26.396 | 1.00 | Pass |
| $m_1$ | 0.90 | 15.810 | 25.414 | 15.810 | 26.396 | 1.00 | Pass |
| $m_1$ | 0.75 | 15.810 | 25.246 | 15.810 | 26.396 | 1.00 | Pass |
| $m_0$ | 1.00 | 15.810 | 25.246 | 15.810 | 26.396 | 1.00 | Pass |
| $m_0$ | 0.90 | 15.810 | 25.246 | 15.810 | 26.396 | 1.00 | Pass |
| $m_0$ | 0.75 | 15.810 | 25.246 | 15.810 | 26.396 | 1.00 | Pass |

**Changing only the nursing cap.** For $(m_1,1)$, set $\alpha_2=26.2$ and keep $\alpha_1=100$. Nursing's conditional cost is $26.086\le26.2$, but the returned pair costs nursing $26.396>26.2$. Both private checks pass and the host returns `pair_rejection`.

## Running the demo

Run from the repository root with Python 3.12.

```sh
python -m pip install -r hospital/requirements.txt
python -m unittest discover -s hospital -t .
python -m hospital.bargaining
```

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
