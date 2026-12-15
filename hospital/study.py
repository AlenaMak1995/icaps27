"""Paired-seed contract evaluation and independent validation for the ward."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .hospital_2d import MEANINGS, run_episode


def acceptable_interval(delta_patient, delta_nurse, change_cost):
    if change_cost < 0:
        raise ValueError("Change cost must be nonnegative")
    if min(delta_patient, delta_nurse) < -1e-9:
        return None
    if change_cost <= 1e-12:
        return (0., 1.)
    lo = max(0., 1-delta_nurse/change_cost)
    hi = min(1., delta_patient/change_cost)
    return (lo, hi) if lo <= hi else None


def change_cost(meaning, theta, gamma=1.):
    if gamma < 0:
        raise ValueError("gamma must be nonnegative")
    return gamma*({"m2": 0., "m1": 18., "m0": 32.}[meaning]+160*(1-theta)**2)


def evaluate(meaning, theta, seeds):
    episodes = [run_episode(meaning, theta, int(seed))[0] for seed in seeds]
    means = {key: float(np.mean([row[key] for row in episodes])) for key in episodes[0]}
    return {"meaning": meaning, "theta": theta, "means": means, "episodes": episodes}


def assess(proposal, baseline, gamma=1.):
    dp = baseline["means"]["patient_cost"]-proposal["means"]["patient_cost"]
    dn = baseline["means"]["nurse_cost"]-proposal["means"]["nurse_cost"]
    h = change_cost(proposal["meaning"], proposal["theta"], gamma)
    interval = acceptable_interval(dp, dn, h)
    result = {key: proposal[key] for key in ("meaning","theta","means")}
    result.update(h=h, delta_patient=dp, delta_nurse=dn,
                  interval=interval, acceptable=interval is not None, nash_product=0.)
    if interval is not None:
        beta = float(np.clip((dp-dn+h)/(2*h),*interval)) if h > 1e-12 else 0.5
        gp, gn = dp-beta*h, dn-(1-beta)*h
        result.update(beta_patient=beta, beta_nurse=1-beta,
                      gain_patient=gp, gain_nurse=gn, nash_product=max(0.,gp)*max(0.,gn))
    return result


def interval95(values):
    values = np.asarray(values,dtype=float)
    mean = float(values.mean())
    half = float(1.96*values.std(ddof=1)/np.sqrt(len(values)))
    return {"mean": mean, "lower": mean-half, "upper": mean+half}


def run_study(training_count=64, validation_count=128, gamma=1., verbose=True):
    """Select on seeds 0..63; assess that fixed deal on seeds 1000..1127.

    The normal confidence intervals describe Monte Carlo uncertainty in
    expected net gains. They do not constitute the paper's formal guarantee.
    """
    training_seeds = list(range(training_count))
    baseline = evaluate("m2",1.,training_seeds)
    contracts = []
    for meaning in MEANINGS:
        for theta in (1.,0.9,0.75):
            result = baseline if (meaning,theta)==("m2",1.) else evaluate(meaning,theta,training_seeds)
            c = assess(result,baseline,gamma)
            contracts.append(c)
            if verbose:
                print(f"{meaning} theta={theta:.2f}: patient={c['means']['patient_cost']:.2f}, "
                      f"nursing={c['means']['nurse_cost']:.2f}, accepted={c['acceptable']}",flush=True)
    improvements = [c for c in contracts if c["acceptable"] and c.get("gain_patient",0)>1e-8
                    and c.get("gain_nurse",0)>1e-8]
    selected = max(improvements,key=lambda c:c["nash_product"]) if improvements else None
    validation = None
    if selected:
        seeds = list(range(1000,1000+validation_count))
        b = evaluate("m2",1.,seeds)
        a = evaluate(selected["meaning"],selected["theta"],seeds)
        gain_patient = [old["patient_cost"]-new["patient_cost"]-selected["beta_patient"]*selected["h"]
                        for old,new in zip(b["episodes"],a["episodes"])]
        gain_nurse = [old["nurse_cost"]-new["nurse_cost"]-selected["beta_nurse"]*selected["h"]
                      for old,new in zip(b["episodes"],a["episodes"])]
        p_ci,n_ci = interval95(gain_patient),interval95(gain_nurse)
        validation = {"nights":validation_count,"seed_start":1000,
                      "baseline":b["means"],"agreement":a["means"],
                      "patient_net_gain_95CI":p_ci,"nurse_net_gain_95CI":n_ci,
                      "positive_both_lower_bounds":p_ci["lower"]>0 and n_ci["lower"]>0}
    result = {"training_nights_per_contract":training_count,"training_seed_start":0,
              "gamma":gamma,"baseline":baseline["means"],"contracts":contracts,
              "selected":selected,"validation":validation,
              "scope":"Synthetic spatial model; heuristic routing; finite contract search; Monte Carlo acceptance."}
    return result


def offer_audit(report):
    c = report["selected"]
    if c is None:
        return []
    rows=[]
    for beta in sorted(set([0.,.25,.5,.75,1.,c["beta_patient"]]),reverse=True):
        gp=c["delta_patient"]-beta*c["h"]
        gn=c["delta_nurse"]-(1-beta)*c["h"]
        rows.append({"patient_share":beta,"nurse_share":1-beta,"patient_net_gain":gp,
                     "nurse_net_gain":gn,"patient_accepts":gp>=-1e-9,"nurse_accepts":gn>=-1e-9})
    return rows


def cost_sensitivity(report,gammas=(1.,2.,4.,8.,20.)):
    rows=[]
    for gamma in gammas:
        contracts=[assess(c,{"means":report["baseline"]},gamma) for c in report["contracts"]]
        improving=[c for c in contracts if c["acceptable"] and c.get("gain_patient",0)>1e-8
                   and c.get("gain_nurse",0)>1e-8]
        best=max(improving,key=lambda c:c["nash_product"]) if improving else None
        rows.append({"gamma":gamma,"outcome":"agreement" if best else "keep disagreement",
                     "meaning":best["meaning"] if best else "m2","theta":best["theta"] if best else 1.,
                     "patient_gain":best["gain_patient"] if best else 0.,
                     "nurse_gain":best["gain_nurse"] if best else 0.})
    return rows


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=int,default=64)
    parser.add_argument("--validate",type=int,default=128)
    parser.add_argument("--gamma",type=float,default=1.)
    parser.add_argument("--output",default="results/study_report.json")
    args=parser.parse_args()
    report=run_study(args.train,args.validate,args.gamma)
    destination=Path(args.output)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,indent=2))
    print("Selected contract:",report["selected"])
    print("Independent validation:",report["validation"])
    print("Saved",destination)