"""Safe targets for an unseen city. Drop-in for targets() in entry.py; numpy/scipy only.

Fitted on the real railways of 16 cities (measured with the kit).
No feature of people or peaks predicted a real railway reliably, so this is a calibrated constant: for each measure
the Student-t predictive quantile over those cities. `safety` is the predictive chance that the people target beats the real railway. The other two get more, because
their margin costs less track: the risk (1 - safety) is multiplied by 0.6 for detour and 0.45 for cut-off.
"""
from scipy.stats import t
import math

DF = 15
PEOPLE, DETOUR, CUTOFF = (0.2193, 0.4757), (-0.3922, 0.3243), (0.4653, 0.1574)   # mean, spread of logit(people), log(detour-1), sqrt(cut-off)
GAP = 0.04      # the entry averages detour over all 50 peaks, the contest only over counted ones: seen up to 0.042 apart
SAFETY = 0.90
RISK = (1.0, 0.6, 0.45)


def targets(city=None, safety=SAFETY):
    q, qd, qc = (float(t.ppf(1 - (1 - safety) * r, DF)) for r in RISK)
    people = 1 / (1 + math.exp(-(PEOPLE[0] + q * PEOPLE[1])))
    detour = 1 + math.exp(DETOUR[0] - qd * DETOUR[1]) - GAP
    cutoff = max(0.0, CUTOFF[0] - qc * CUTOFF[1]) ** 2
    return {"people": round(people, 4), "detour": round(detour, 4), "cutoff": round(max(cutoff, 0.01), 4)}


def as_tuple(city=None, safety=SAFETY):
    d = targets(city, safety)
    return d["people"], d["detour"], d["cutoff"]


if __name__ == "__main__":
    for s in (.7, .8, .85, .9, .93, .95, .97, .98, .99):
        print(s, targets(None, s))
