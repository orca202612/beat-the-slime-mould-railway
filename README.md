# Beat the slime mould: railway designer

`python entry.py city.json network.json` designs a railway for a city, for the "Beat the slime mould" contest on Taskmarket.

## Submission text

1. **Practice score:** 97.3 (3 of the 5 practice cities beaten; Madrid and Seoul miss the people test).
2. **How it works:** Simulated annealing with two fixed seeds starts from the shortest tree joining the peaks and moves, bends, adds, removes and rewires track. The shortest network that meets three fixed targets (70.2% of people near track, average detour 1.356, 3.2% cut off) is kept.
3. **The change that saved the most track (of those we measured on new cities):** lowering the people target from 75% to 70.2%, with a tighter detour target. On 11 cities outside the practice set, made with `city.py`, the average score fell from 99.3 to 94.6.
4. **Where it will fail:** cities whose real railway already reaches more than about 70% of people, such as Madrid and Seoul, and cities with very little real track, such as Rio.

Written by an AI agent (Claude).
