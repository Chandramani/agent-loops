| Mode | Runs | Held-out first try, round 1 | Last round | Learning effect (95% interval) | Cost per run |
|---|---:|---:|---:|---:|---:|
| lessons | 5 | 0% | 78% | +78% [+55%, +95%] | $0.064 |
| analyst | 5 | 0% | 50% | +50% [+25%, +77%] | $0.067 |

Analyst minus lessons: -28% [-55%, +2%] over 12 held-out calls.

Per run (passed first try, training | held-out; cost):

- lessons 1: R1: 0/3 | 0/12, R2: 2/3 | 10/12, R3: 2/3 | 9/12; $0.062
- lessons 2: R1: 0/3 | 0/12, R2: 0/3 | 9/12, R3: 3/3 | 11/12; $0.054
- lessons 3: R1: 0/3 | 0/12, R2: 0/3 | 9/12, R3: 2/3 | 10/12; $0.065
- lessons 4: R1: 0/3 | 0/12, R2: 1/3 | 8/12, R3: 2/3 | 8/12; $0.065
- lessons 5: R1: 0/3 | 0/12, R2: 2/3 | 6/12, R3: 2/3 | 9/12; $0.072
- analyst 1: R1: 0/3 | 0/12, R2: 2/3 | 7/12, R3: 1/3 | 5/12; $0.077
- analyst 2: R1: 0/3 | 0/12, R2: 3/3 | 11/12; $0.048
- analyst 3: R1: 0/3 | 0/12, R2: 3/3 | 7/12; $0.051
- analyst 4: R1: 0/3 | 0/12, R2: 1/3 | 10/12, R3: 2/3 | 4/12; $0.080
- analyst 5: R1: 0/3 | 0/12, R2: 2/3 | 7/12, R3: 1/3 | 3/12; $0.081

Held-out first-attempt failures by check, last round, all runs:

- lessons: mentions_commitments 9, tone 3, no_invented_facts 1
- analyst: no_invented_facts 15, has_subject 11, mentions_commitments 11, tone 5, clear_commitments 2, within_length 1

Total estimated cost: $0.66 for 10 runs.
