# Frozen Replay and Reference Observations

These observations were recorded from the live Warehouse RL Lab site on 1 December 2026, Singapore time. They were moved here from the report draft so the frozen results can be read separately from the site's training CSVs. The original CSV archive and the individual CSVs are listed in the [evidence index](../README.md).

## V0 navigation

The evaluation used the same B6 start, I6 delivery dock, and static floor for the frozen policies trained with seeds 17, 42, and 73. All three completed the hosted round trip in 14 ticks with 14 energy units used per policy. The minimum-time reference dropped off at I6 on tick 7 and returned to B6 on tick 14.

## V1 stocked racks

The policies trained with seeds 17, 42, and 73 each faced a carton order and a refill order on the original floor. All six completed and matched the route reference. In the seed 73 refill trace, the robot reached bay B at H9 on tick 9, waited on tick 10 to load the refill and reduce bay stock from one to zero, and delivered at I6 on tick 14. It consumed 13.2 energy units and matched the reference time.

## V2 charging dock

Seed 42 was evaluated on carton and refill orders at 14 and 12 starting energy units. The frozen policy delivered and matched minimum time in three of four cases. On the 12-unit refill case, it used zero charging ticks, consumed all 12 starting units, and depleted at tick 15. The reference waited at the dock on ticks 1 and 2 to charge to 14 units and delivered on tick 16 with 0.8 units remaining.
