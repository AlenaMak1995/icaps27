# Bargaining over quiet hours

Run from the repository root in a virtual environment with Python 3.12.

```sh
python -m pip install -r hospital/requirements.txt
python -m unittest discover -s hospital -t .
python -m hospital.quiet_hours
python -m hospital.demo --help
```

The last two commands audit the nine norms and show visualization options.
Keep the audit and the centralized Nash benchmark in study.py outside agent prompts.

## Connecting negotiators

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
