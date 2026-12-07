# Frozen Replay and Reference Observations

Recorded from **Policy evaluation**, **Trace details**, and the end of the selected policy and reference traces on the live Warehouse RL Lab website on 4 December 2026, Singapore time. Each training run used seed 42. Select the corresponding environment in **Configure**, then use **Policy replay** to set the floor, fleet case, or action mode after training. These observations accompany the original training CSVs in this folder and support the V3–V7 sections of Part B.

## V3 pack and stage

Q-learning completed 3/4 and matched minimum time in 2/4, with one depletion. On the low-charge refill replay, the policy picked up the order and depleted at tick 26 with zero charging waits. The reference charged for two ticks and staged at tick 19.

## V4 multiple layouts

| DQN training floors | Evaluation summary | Selected held-out refill trace |
| --- | --- | --- |
| Original only | Original floor 2/4 completed and 2/4 minimum-time matches. Held-out offset floor 0/4 completed and one depletion. | The policy reached the 100-tick limit. The site reported a 19-tick reference. |
| Original and parallel aisles | Original floor 2/4 completed and 2/4 minimum-time matches. Held-out offset floor 0/4 completed and four depletions. | The policy depleted at tick 38. The site reported the same 19-tick reference. |

## V5 shared aisles

DQN completed and matched minimum time in 4/8 cases, with four depletions. The scripted robot parked in 8/8. In the displayed low-charge refill case, both the policy and the reference staged in 19 ticks. The policy recorded zero denied moves and zero stall ticks on that trace.

## V6 two learning robots

| PPO replay mode | Evaluation summary | Selected trace and reference |
| --- | --- | --- |
| Sampled | Both orders staged in 27/32 and matched minimum time in 10/32. Staged 58/64 individual orders. Denied moves 42 and 38 by robot. Total stall ticks 39. | With AMR 1 assigned the carton and both batteries at 19/21 units, the policy and joint reference staged both orders in 17 ticks. The policy used 28.8 energy units. |
| Greedy | Both orders staged in 4/8 with no minimum-time matches. Staged 8/16 individual orders. Denied moves 137 and 138 by robot. Total stall ticks 138. | In the same displayed case, the greedy policy depleted at tick 40. The joint reference staged both orders in 17 ticks. |

## V7 continuous fulfillment

V7 used the same frozen sampled policy on both 80-tick workloads. The site reported eight policy trials per workload. The selected traces began with the carton order. The dispatch reference values are from those selected traces.

| V7 workload | Policy mean orders per 100 ticks | Policy mean end backlog | Policy mean queue ticks | Selected policy trace | Selected dispatch trace |
| --- | ---: | ---: | ---: | --- | --- |
| Paced | 4.22 | 2.63 | 7.38 | Staged 4/6, backlog 2, queue 9 ticks | Staged 4/6, backlog 2, queue 11 ticks |
| Burst | 4.53 | 8.38 | 6.25 | Staged 4/12, backlog 8, queue 6 ticks | Staged 4/12, backlog 8, queue 11 ticks |
