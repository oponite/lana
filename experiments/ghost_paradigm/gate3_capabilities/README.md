# Gate 3 capability contracts

The six capability experiments use three task families:

| Family | Experiments |
| --- | --- |
| Numerical/statistical | scaling, distractors, transfer, continual revision |
| Symbolic/compositional | transfer, withheld composition |
| Sequential decision | transfer, continual adaptation, adaptive computation |

The scaling series is 8, 32, 128, 512, and 2,048 distinct units when feasible.
The distractor series holds 32 useful units fixed and adds 0, 32, 128, 512,
and 2,048 distinct irrelevant units. Transfer uses A/B/C to learn held-out D.
Composition withholds K1+K3+K4. Continual learning changes only C. Adaptive
compute evaluates easy, medium, and hard inputs.

All experiments run learned, random, oracle, all-memory, and relevant disabled
controls. They report cold and warm timing under locality-rich and low-locality
ordering.

The primary route and composer cannot receive hidden unit identities or the
withheld chain. The evaluator may use those hidden values only for scoring.
