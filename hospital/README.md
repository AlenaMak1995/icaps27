# Bargaining over quiet hours

Run from the repository root with Python 3.12.

```sh
python -m pip install -r hospital/requirements.txt
python -m unittest discover -s hospital -t .
python -m hospital.bargaining
```

The last command runs a host-side audit of nine norms. Each is a pair
$\varphi=(m,\theta)$. The initial norm is $(m_2,1)$. The audit uses eight
equally likely synthetic schedules, $\omega=(1,1)$ and example cost caps
$(\alpha_1,\alpha_2)=(100,65)$. Keep the audit out of both prompts.

## Connecting LLM negotiators

Create the model once and reuse it across offers and sessions. Give each LLM
only its bound query tool. The LLMs exchange just `meaning` and `theta`.

```python
from hospital.bargaining import BargainingSession
from hospital.lp import HospitalEvaluator

model = HospitalEvaluator(seeds=range(8))
host = BargainingSession(model, alpha1=100, alpha2=65)
query_patient = host.private_tool("patient")
query_nurse = host.private_tool("nurse")

offer = {"meaning": "m1", "theta": 1.0}
patient_feedback = query_patient(**offer)  # private to operator 1
nurse_feedback = query_nurse(**offer)      # private to operator 2

# Once both negotiators choose the same offer, run this on the host.
result = host.finalize(**offer)
if result["accept"]:
    x1, x2 = result["x1"], result["x2"]
else:
    print(result["status"])  # conditional_rejection or pair_rejection
```

The nine-offer experiment uses `m2`, `m1`, `m0` and $\theta\in\{1,0.9,0.75\}$.
The solver accepts any finite $\theta\in[0,1]$. To reproduce the grid, have
the host validate proposals against `hospital.quiet_hours.NORMS`.

A private query returns `conditional_accept`, status, reason, minimum cost,
own cap, slack (cap minus cost), and the probability under the conditional
pair. Only the host sees `result`, which includes the pair check when both
conditional checks pass. Keep the initial norm as a separate disagreement
outcome if negotiations fail. It may exceed the caps.

For example, with the defaults above, $(m_2,1)$ exceeds both caps.
$(m_2,0.75)$ passes with probability 0.75 and expected costs 95.230 and
61.455. Under $(m_1,1)$ the nurse sees a conditional cost of about 26.09.
The returned policies together cost nursing about 26.40. Setting
$\alpha_2=26.2$ makes both private checks pass and the pair check fail.

## Decisions and PLTL

Each seed specifies a complete task schedule in the existing six-room
Gymnasium ward. The schedule is observed at reset, as in the simulator.
The model has two decisions, at ticks 0 and 70. Each decision covers 70 ticks.

| Operator | Action 0 | Action 1 |
|---|---|---|
| 1 (patients) | Defer routine dispatch | Allow routine dispatch |
| 2 (nursing) | Defer time-sensitive dispatch | Allow time-sensitive dispatch |

The actions select requests that can initiate a robot trip. The dispatcher
still routes the robot and bundles all due tasks at service. Urgent staff
response stays active. Starting at tick 140 both kinds can initiate trips.
The night ends at tick 260. Patient cost includes sleep disturbance and
delayed care. Nursing cost includes work, movement, queueing and delayed care.
The LP uses the simulator's cumulative costs without a norm-change charge.

```math
\Pr_p\!\left[G\big((\mathrm{quiet}\land\neg m)\to
            \neg\mathrm{enter\_room}\big)\right]\ge\theta .
```

Here `enter_room` is a successful robot entry. The exception $m_2$ holds
for a due urgent request in that room. $m_1$ also includes a due time-sensitive
request with deadline before tick 140. $m_0$ includes any due request.
The monitor records the first forbidden entry and stays violated for the rest
of the night. The LP also requires probability 1 of no missed urgent deadline.

`lp_model.py` enumerates all 16 joint action histories per schedule with the
stochastic doorway shield disabled. Each state records the schedule index
and prior joint actions. Each schedule has five decision states and 20 edges.
The final edges carry the full-night costs and 0/1 monitor values. The LP
is exact for this finite distribution and these two decisions. It provides
no guarantee for unseen schedules, unobserved future requests or arbitrary
tick-by-tick control. All numbers are synthetic.

## Conjectures and task distributions

Use a common distribution $p$ over nights when both costs come from the same
task queue. A schedule includes the rooms, release times and deadlines of
eight routine, four time-sensitive and two urgent requests. The model treats
the cost functions as known. It does not infer private preference weights. Each observer $i$ can instead supply beliefs $b_{i1}$ and $b_{i2}$
over the same schedules for the two cost terms. Each defaults to $p$.
A belief is sufficient for a conjecture. The cost under that belief can
differ from the true expectation if the distribution is misspecified.

For operator $i$ the joint occupation measure $x$ solves

```math
\begin{aligned}
\min_{x\ge0}\quad&
\omega_1\mathbb E_{d\sim b_{i1}}[J_1\mid d]
+\omega_2\mathbb E_{d\sim b_{i2}}[J_2\mid d]\\
\text{s.t.}\quad&
A_{\mathrm{flow}}x=b_{\mathrm{flow}}(p),\quad
q_m^\top x\ge\theta,\quad q_{\mathrm{urgent}}^\top x\ge1 .
\end{aligned}
```

Root flow is $p(d)$ for schedule $d$. An expected cost under $b_{ij}$
therefore uses edge cost $C_j(e)b_{ij}(d)/p(d)$. Every modeled schedule
must have positive $p(d)$. Belief weights may be zero. Both the PLTL row
and the final expected costs use $p$. Changing the belief changes the
objective and can change the chosen policy.

```python
# All distributions follow the seed order. Either view can specify both beliefs.
model = HospitalEvaluator(seeds=[0, 1], probabilities=[0.3, 0.7])
host = BargainingSession(
    model, alpha1=100, alpha2=65,
    patient_view={"nurse_belief": [0.4, 0.6]},
    nurse_view={"patient_belief": [0.5, 0.5]},
)
```

`HospitalEvaluator.solve_conjecture` takes the other operator's marginal
from the joint LP, preserving randomization. The patient uses `x2_hat` and
nursing uses `x1_hat`. Unreachable states default to action 0. The joint
solution may correlate actions, so its reported objective and probabilities
apply to that solution only.

The road and hospital evaluators share `OccupancyEvaluator` in `evaluator.py`.
`solve_o1` and `solve_o2` each fix the other policy and minimize the operator's
expected cost under the same PLTL and hard constraints. Comparing the minimum
with $\alpha_i$ tests conditional feasibility. `evaluate_pair` recomputes the
flow using independent actions from both returned policies. This checks
one concrete pair. A rejected pair does not prove that no feasible pair exists.

## Original fixed-dispatch simulation

```sh
python -m hospital.quiet_hours
python -m hospital.demo --help
```

Two agents represent patients and nursing staff. One fixed dispatch controller executes the norm.
This simulator estimates costs on matched nights. It does not implement the road model's
independent policies, conjectures or robust acceptance theorem.

Exchange only the meaning and probability in the first experiment.
Keep the change cost split equal. Optionally negotiate beta_patient in [0,1] as a third field.
The host should bind each private tool to its own role.

```python
from hospital.quiet_hours import make_evaluator
check = make_evaluator(seeds=range(32), gamma=1)
offer = {"meaning": "m1", "theta": 1.0}
patient = check("patient", **offer)
nurse = check("nurse", **offer)
agreed = patient["accept"] and nurse["accept"]
```

Quiet hours end at tick 140 of 260. During quiet hours the robot may enter for
an urgent request (m2), also for time-sensitive care that cannot wait (m1),
or for any due authorized request (m0). Theta is 1, 0.9 or 0.75.
It is the probability of enforcing the norm for the entire night.
The default on disagreement is m2 at 1. Record it separately from new agreements.

Each side accepts if its mean cost reduction from disagreement covers its share
of gamma times [s + 160(1-theta)^2], where s is 0, 18 or 32 for m2, m1 or m0.
Patients value sleep and timely care. Nurses value reduced workload and delays.
With seeds 0 through 31 and equal shares, all eight changes pass at gamma=1.
Try gamma=4 to introduce rejections. Report gamma and the number of mutually
acceptable changes. Recheck selected offers on fresh seeds, e.g. range(1000,1100).
All costs and schedules are synthetic.
