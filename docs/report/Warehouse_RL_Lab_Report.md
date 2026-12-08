---
title: Learning to Fulfill Warehouse Orders
subtitle: A V0–V7 Reinforcement Learning Study on Warehouse RL Lab
date: "8 December 2026"
---

> **Evidence status.** The current scratch-only trials and service-reward experiments were collected on 8 December 2026. The earlier route-guided pilots were collected on 1–4 December 2026 and remain historical evidence for their identified releases. [Run provenance](#run-provenance) and [evidence registry](evidence/README.md).

# Abstract / Executive Summary

Warehouse robots must deliver the right item, complete the required services, and manage charge and shared resources as orders arrive. The study compares Q-learning, SARSA, DQN, and PPO trained from scratch on V0–V7. The local runner and website share the training engine and frozen evaluation logic. Q-learning and SARSA passed all four V0 confirmation trials. In V1, Q-learning and PPO each passed all eight trials in different rounds. In V2, SARSA passed 16/16 varied-charge trials and 8/8 original replication trials. In V3, SARSA and PPO each passed 16/16 reserved trials, with SARSA averaging fewer ticks. In V4, factored PPO passed 32/32 trials on two offset floors excluded from training. In V5, Q-learning passed 32/32 reserved charge and traffic trials. In V6, Q-learning passed 16/16 reserved mixed-charge trials with both orders staged in every case. In V7, factored SARSA with development checkpoint selection passed 16/16 trials across two reserved panels and staged four orders in every 80-tick shift with zero depletions and stalls. Dispatch remains the V7 operational reference. Facility performance requires measured warehouse data.

> **Configuration status.** The current dashboard supports the scratch-only reproduction settings, including varied starting charges, individual event rewards, and checkpoint selection. The V3–V6 records identify the compatible simulator by hash. V0 ends at the dock. V2–V7 use 50-unit batteries, with full-charge defaults and an explicit 12-unit trial in V2–V6. [Scratch-only study](#scratch-study) and [V3–V6 reproduction files](#scratch-operations-follow-up).

# 1. Introduction and Problem Statement

## 1.1 Warehouse problem

An autonomous mobile robot (AMR) can follow a route between fixed stations. Fulfilling an order adds decisions about which bay to visit, when to recharge, whether the item has been packed, and when a shared aisle or service station is available. A path can be short and still fail the workflow if the robot carries the wrong item, misses packing, or runs out of energy. A shift introduces a further distinction between finishing one successful route and clearing the orders released over time.

Warehouse operations needs to know whether orders finish correctly and which constraints leave work unfinished. Dispatch needs a dependable rule for assigning orders and moving robots through shared resources. Packing needs visibility into arrival queues and service demand. The study gives these stakeholders a common basis for inspecting outcomes. A valid staged order represents completed outbound work. Charge, movement denial, packing wait, and backlog explain where a shift loses capacity.

## 1.2 Research question and objectives

**Central research question.** How can machine learning help autonomous mobile robots fulfill orders reliably and efficiently as warehouse workflows become more complex?

**Supporting question.** How far can the current learner handle the workflow, and what evidence justifies changing it as new requirements are added?

**Research objectives**

1. **Establish fixed-floor competence in V0–V1.** Determine whether tabular Q-learning can complete the one-way V0 delivery and fulfill both stocked-item orders. Measure valid completion, route time, and energy against the shortest valid route.
2. **Evaluate reliability as constraints are added in V2–V6.** Determine how starting charge, packing, floor layout, traffic timing, and two-robot coordination affect valid completion. Use matched cases to assess changes in training or execution and record failures, route time, energy, and movement conflicts where applicable.
3. **Compare shift-level performance in V7.** Evaluate learned movement against deterministic dispatch under the same paced and burst order releases. Compare staged orders per 100 ticks, end-of-shift backlog, and packing queue time.

## 1.3 Scope and outputs

This applied reinforcement learning study evaluates one-way V0 and 50-unit batteries in V2–V7 using the scratch-only protocol. It preserves the earlier guided runs as historical evidence for their own settings and releases. [Section 3.1](#simulation-environment) describes the floors and reference missions. [Appendices A–C](#study-appendices) contain preserved run settings, measurement definitions, and case-level evidence.

# 2. Background and Related Work

## 2.1 Route planning and dispatch

A route planner can identify the shortest feasible mission given a floor and known service rules. Its value here is diagnostic. If the route planner charges twice and completes a refill order, a learned policy that depletes establishes a failure to achieve a feasible outcome under those conditions. The joint route reference adds both robots' constraints in V6. In V7, the relevant comparison is an executable dispatch heuristic facing an ongoing workload. Its throughput is an observed benchmark under the simulation rules, with scope limited to the tested release schedules.

Wurman, D’Andrea, and Mountz (2008) describe warehouse automation in which autonomous vehicles, task allocation, and coordination work together to support pick, pack, and ship operations. Their system motivates keeping destination assignment, service rules, and route execution explicit in the study. Warehouse RL Lab models a small two-robot system and uses its own stock, staging, and service rules. Comparisons in the literature provide context for the design choice. The site's routes and shifts provide the report's measured evidence.

## 2.2 Learning candidates

| Approach | What it estimates or chooses | Why it fits a phase | Main question left for evaluation |
| ---- | --------- | --------- | -------- |
| Tabular Q-learning | An action value for each encoded state and legal action. | The initial floor is fixed and the workflow state is discrete. | Can the table learn the extra charge and service decisions from the available interactions? |
| SARSA | Action values updated using the next action chosen by the current exploratory policy. | The charging and fleet tasks use discrete service states, and shared components can reuse experience across charge and peer conditions. | Can a scratch-trained policy complete the workflow consistently on reserved charge and arrival cases? |
| Deep Q-network (DQN) | A vector of action values produced by a shared function of the input features. | Geometry and service progress can share a representation across layouts. | Do features and varied training experience carry over to another floor and to moving peers? |
| Local proximal policy optimization (PPO) | A probability distribution over each robot's legal actions, using a local value estimate during training. | Two robots can sample alternatives when their preferred moves conflict. | Does sampling improve coordination, and does learned movement improve recurring-order operations? |
| Route or dispatch reference | A feasible route or a deterministic operating policy using modeled constraints. | Provides the reference for feasibility, time, or shift throughput. | How much of the gap occurs in routing, service, traffic, or the release schedule? |

Watkins and Dayan (1992) describe Q-learning as incremental learning of state-action values. The update uses the observed reward and the highest estimated next-state action value. A discrete table lets us hold the learner constant while adding pickup, charge, and packing. A separate table entry for a new encoded state limits reuse of experience across different layouts.

Mnih et al. (2015) demonstrate learning action values with a neural network from a shared input representation. The project's DQN uses warehouse observations so similar features across floors can call on the same fitted network. The historical layout comparison included guided exploration and progress shaping. The current scratch-only protocol excludes route guidance and route-derived reward terms.

Schulman et al. (2017) describe PPO and its clipped policy optimization objective. Here, each robot acts from local observations and learns from a team reward using a local actor and critic. A frozen actor can sample from its probabilities or choose an action greedily. Holding the policy fixed and switching its action rule gives a direct test of execution behavior. A comparison with a centralized critic would answer a separate training question.

## 2.3 Research contribution

The study links each change in operational requirements to a proposed learner or system change, then compares frozen decisions against the relevant reference. The progression supplies a fixed-floor benchmark, a charging diagnosis, layout and traffic interventions, paired fleet replay, and repeated dispatch comparisons. The research question is whether each change earns its place under the tested requirements. The report uses route and service events to interpret model results and shift outcomes to judge operating consequences.

# 3. Dataset / Environment and Exploratory Analysis

## 3.1 Simulation environment {#simulation-environment}

The simulator uses 10 × 10 grids with blocked cells and walkable aisles. The original floor places home at B6 and the dock at I6. Figure 1 shows the services activated in V0–V3. Figure 2 shows the three V4 floors and their roles in the layout comparison. Figure 3 shows shared aisles, two-robot coordination, and recurring fulfillment in V5–V7. The floor plans and route overlays come from packaged simulator v14, revision `34a6a258e0a9b0614aae2db4f91eb703e8fc8c9d`, used for the controlled study. The overlays show simulator references for the cases named in each panel.

::: {#fig-fixed-floor}
![Figure 1. V0–V3 on the original floor. (a) The V0 reference delivers at tick 7 and returns home at tick 14 along the dashed path. (b) V1 activates carton and refill bays. (c) V2 adds charging at home, where the low-charge refill reference waits twice. (d) V3 adds packing at H6 before the final move to staging at I6, shown in green. The station and grid legend also applies to Figures 2 and 3.](figures/study-floors-v0-v3.png){width=5.7in}
:::

::: {#fig-layout-transfer}
![Figure 2. The V4 floor layouts. (a) The original floor was used in both training conditions and in evaluation. (b) The parallel-aisle floor was added in mixed training. (c) The offset cross-aisle floor was withheld from training and used to evaluate transfer.](figures/study-floors-v4.png){width=5.7in}
:::

::: {#fig-shared-floors}
![Figure 3. V5–V7 shared-resource floor plans. (a) The replenishment robot travels between E5 and F7 and back. The highlighted cells show overlap with the low-charge refill reference at release tick 10. (b) Two learning robots start at separate chargers and share packing and staging. (c) V7 opens H5 and uses queue bays at G6 and H5. The paced dispatch reference shows AMR 1's first order and return to its charger. Packing serves the shared queue in first-in, first-out order and takes three ticks.](figures/study-floors-v5-v7.png){width=5.7in}
:::

The action space is Up, Right, Down, Left, and Wait. Moving consumes one synthetic energy unit. Waiting or attempting a denied move consumes 0.2 units in the applicable energy model. A legal wait can pick, pack, or charge according to the robot's cell and order state. An episode resets the scenario, including positions, stock, orders, and charge as applicable. Capacity is a simulator setting. Ticks and energy units have no facility conversion in this study.

| Phase | Current foundation-aligned configuration | Historical evidence configuration |
| --- | ------------------------ | -------- |
| V0 | Fixed original-floor one-way delivery to the dock | Delivery and return to home |
| V1 | Carton or refill on the original floor | Same workflow |
| V2 | Full 50-unit standard run or dedicated 12-unit low-charge trial | Both items at 14 units full or 12 units low |
| V3–V5 | Full 50-unit standard run or dedicated 12-unit low-charge trial | 16 units full or 14 units low |
| V6 | Two assignments with both AMRs at full 50 units or both in a dedicated 12-unit low-charge trial | Mixed 21-unit full and 19-unit low cases |
| V7 | Paced six-order or burst twelve-order shift, each with two possible first items, at 50 units per AMR | Same workload at 42 units per AMR |

The historical V0 reference delivered at tick 7 and returned at tick 14. The current one-way reference ends at the dock at tick 7. The historical capacity values above are retained to make the evidence auditable; they do not describe the current simulator. The termination and capacity changes require new matched references and frozen evaluation. [Run settings and provenance](#run-provenance).

## 3.2 Training and evaluation records

The data are simulator event records generated for this project. The private website provided thirteen initial training exports and one additional v15 V4 export, totaling 15,500 completed episodes or shifts. These are the rows exported for target training. Warm-up activity is recorded separately as aggregate episode and tick counts. The local v14 follow-up added structured training, frozen evaluation, and trace tables to support controls the initial browser exercises did not provide. The evaluation corpus includes manual inspection of selected traces and scripted replay summaries.

Training rows record the episode index, outcome, tick count, energy, reward components, and service events applicable to the phase. A blank `pack_tick` may reflect a phase with no packing service or a mission that did not reach packing. Compare rows within the same phase and outcome before interpreting blanks. Simulated ticks, zero denials, and successful deliveries are valid measurements. Keep failed and timed-out episodes in the dataset. Resolve duplicate records by run identity and episode or replay identity. The same seed and case may legitimately appear in multiple experimental conditions. Appendix B lists keys, units, and event-field conventions.

## 3.3 Initial exploration of the data

The V0 and V1 learning curves show improvement across the three independently seeded training runs. The baseline V0 runs completed 3,777 of 4,500 training episodes and V1 completed 3,806 of 4,500. Every run finished its last 25 episodes successfully. Frozen replay removes training exploration and answers whether the learned action choices complete the fixed route. The three V0 evaluations and six V1 evaluations all matched their route references. Use the learning curve to inspect training behavior and the frozen results to judge the selected policies. See [Appendix C.1 for V0](#evidence-v0) and [Appendix C.2 for V1](#evidence-v1).

![Figure 4. V0 and V1 training completion in consecutive blocks of 100 episodes. Lines are the three-seed means. Shading shows the minimum and maximum seed result in each block.](figures/live-training-completion.png){width=5.7in}

Charge splits reveal risks hidden by aggregate completion. In the first local three-seed runs, V2 completed 6/6 full-charge and 2/6 low-charge cases. V3 completed 6/6 full-charge and 1/6 low-charge cases. The low-charge refill depleted under all three policies in both phases. The matching reference could charge and finish. That repeated, feasible failure made charge the first target for controlled refinement. See [Appendix C.3 for V2](#evidence-v2) and [Appendix C.4 for V3](#evidence-v3).

## 3.4 Development and confirmation coverage

| Use of cases | Scope in this study | Interpretation |
| -------------- | -------------------- | ---------------- |
| Training | Conditions are generated within each selected phase and seeded at the start of a run. V4 trains on the original floor alone or the original and parallel floors. | Trajectories provide experience for the learner. |
| Development | Fixed item and charge cases, the inspected offset floor, matched traffic, V6 replay modes, and both V7 workloads. | Supports matched diagnosis and method selection within these cases. |
| Confirmation by retraining | V2 uses seeds 101, 137, and 181 after development on 17, 42, and 73. The four fixed V2 scenarios remain the same. | Tests repeatability across new training randomness. |
| Independent environment confirmation | A fresh V4 floor, additional traffic or release schedules, and measured facility observations. | Planned work to test transfer beyond the development scenarios. |

The offset cross-aisle floor was excluded from training. Its outcomes had already been inspected in the live study before the repeated runs, so it is an evaluation-only floor with prior study exposure. The V6 and V7 trials reuse policies across cases and, in V7, across action samples. The independent unit is the trained seed when assessing training variation. The trial count describes coverage across seed, case, and action sampling.

All coverage in this section refers to the historical simulator configuration. Confirmation for the current foundation-aligned dashboard begins with fresh one-way V0 and 50-unit V2–V7 runs.

# 4. Methodology and System Design

## 4.1 Business and system workflow

| Warehouse step | Responsibility in the simulator | Measure or event for operations |
| --------- | ---------------------- | ------------ |
| Release | The workload schedule makes orders available at defined ticks. | Orders released and time of release. |
| Assign | The dispatcher assigns an eligible robot and reserves stock in V7. Earlier phases start with an assigned case. | Assignment, available stock, unassigned orders. |
| Pick | The policy routes to the requested bay. The simulator checks item, tote state, and stock. | Valid pickup tick and order identity. |
| Pack | The policy routes to packing. The service rule controls access, wait time, and completion. | Packing tick and queue wait. |
| Stage | The policy brings the packed order to staging. The simulator awards completion once. | Staged order and elapsed or cycle time. |
| Return and charge | The robot returns to its charging point in the recurring workflow. Station and charge rules govern readiness for another assignment. | Energy, replenishment, depletion, and robot availability. |

The dispatcher answers who handles the next available order. The policy answers what movement or wait action each learning robot requests on the current tick. The simulator applies legal movement, inventory, charging, packing, and conflict resolution. In the shared phases it resolves simultaneous requests and prevents conflicting moves. This division allows experiments with learned movement under the same operating rules and helps localize whether unfinished work accumulated before assignment, while traveling, or at packing. [Simulated phase designs](#simulation-environment).

## 4.2 Research, training, and visualization on the site

1. Open **Configure → Reproduce a study run** and paste the `config_json` value for one seed from the local runs CSV. Select **Load study settings**. This restores the phase, learner, seed, episode budget, reward weights, and applicable learner, floor, and battery settings.
2. Start training. **Download CSV** records the effective run settings, per-episode outcomes, ticks, and reward components.
3. After training, open **Study evaluation**, select the panel specified by the run manifest, and choose **Evaluate frozen policy**. Save the per-case results with **Download study results**. Repeat for each training seed to reproduce the aggregate.
4. Use **Policy replay** and **Trace details** to compare the learned and reference movements, pickup, charging, packing, conflicts, and staging. The trace viewer can use different selected scenarios from the study panel.
5. The local runner automates the same training and matched frozen tests across seeds, configurations, and learners. Record the release, run settings, and outputs. [Controlled comparison design](#controlled-runs).

Study results files also carry the simulator fingerprint and evaluation panel. Importing one restores the panel and checks that the website has the recorded simulator version. The importer rejects unknown learner settings and reward weights. A plain `config_json` value carries the training settings, so use the matching manifest for its simulator fingerprint and panel.

[Appendix D](#dashboard-demonstration) illustrates the browser workflow from configuration to frozen replay.

## 4.3 Common seven-step research procedure

1. **Verify the case.** Specify valid completion, check the workflow rules, and establish a feasible matched route, joint route, or dispatch reference. Decide which cases will diagnose performance and which will be used for confirmation.
2. **Train with a fixed reward and default settings.** Define the reward terms first and hold their weights constant while establishing the baseline. Train the justified candidate using its default hyperparameters. Record seeds, target ticks, episode counts, and pretraining.
3. **Evaluate and diagnose.** Freeze the policy. Compare completion, efficiency, and failure modes on matched cases. Use trace evidence to decide whether the limiting factor warrants a change to the scenario coverage, state, action execution, reward, or learner settings.
4. **Refine the reward if warranted.** Keep the learner and its settings fixed. Change one justified reward term and assess the effect on operational outcomes in development cases. Retain the original reward when the change offers no measured improvement.
5. **Recheck the shortlist if the reward changes.** Give the shortlisted configurations the same revised reward, interaction budget, and scenario panel. Select finalists against the operational criterion established for the phase.
6. **Tune finalists if needed.** Hold the selected reward fixed and vary a small number of settings with a stated rationale. Choose on development outcomes, then freeze the configuration for confirmation.
7. **Evaluate the frozen choice.** Confirm the selected configuration on reserved cases or with independent training seeds on a fixed case panel. Compare it against the operational reference. Record which confirmation was completed and which requires a new environment or case panel.

The same order governs all eight phases. Steps 4–6 are conditional on the prior result. Each phase's record identifies the evidence that justified taking or skipping a step and the confirmation scope achieved. Completion takes priority over realized route cost. A high episode reward cannot substitute for a valid delivery or staged order.

## 4.4 State, actions, and reward

**Scratch-only protocol.** Each fit initializes new learner parameters. Tabular policies use a shared initial value for all actions in an unseen state. DQN initializes its network from the training seed. Fleet PPO starts with equal action logits over allowed actions. The simulator supplies positions, assignments, service status, battery charge, and legal actions. Action ranking, exploration, inputs, and training rewards omit shortest-path recommendations, route-derived progress, and preset directional preferences. Shortest-path routes and the reference dispatcher are available for evaluation. V7’s packing admission and service rules apply. The optional joint battery-reservation controller is outside this experiment.

Tabular policies use a discrete state key with the relevant position and workflow fields. The state expands with item, tote and pickup status, charge, or packing progress where those decisions apply. The DQN packages use shared numerical observations that represent geometry, action affordances, and service progress. In fleet phases, observation and action selection are local to each robot. The simulator retains global state for resolving inventory, services, and conflicts. Action masks reflect legal moves; the movement resolver handles conflicts that depend on both robots' requests.

The charging follow-up groups measured battery levels using `floor(charge / band width)` for table-based learners. A zero width keeps the exact reading. The training protocol can alternate between 12 and 50 units or draw, with equal probability, from the low-charge group {10, 12, 16, 20} and high-charge group {40, 44, 46, 50}, then draw uniformly within that group. The V7 tabular follow-up tests a state that records the other robot's position only when it occupies an adjacent legal destination. It also tests assigning each AMR's learning reward from its own events. The dashboard still reports the summed shift return. These settings leave the simulator's movement, service, and battery rules intact.

The V4 compact observation expresses coordinates in a frame reflected toward the current service location. It applies the same reflection to every possible movement and converts the selected movement back to the floor's coordinates. The tabular key caps each coordinate difference at three cells and groups service stages away from the service cell. The network receives coordinate differences, battery charge, service state, and wall-based action availability. The generated-floor option uses the original floor and 96 connected aisle grids. The offset-floor option uses the original floor, 32 of those grids, and 128 generated staggered-aisle grids. The parallel-aisle floor supplies checkpoint selection cases. Both offset evaluation floors are excluded from these training pools.

The V5 compact observation uses the replenishment robot's displacement within two Manhattan cells and its current active state. It drops the exact release countdown and route index from the tabular state. V6 can sample the starting charge of each robot independently and observe the peer within two cells. Its optional individual reward uses each robot's own events, while the episode export continues to show the team return. V6 checkpoint selection ranks snapshots from the second half of training on the development cases every 750 episodes and at the final episode. Frozen confirmation uses the selected snapshot and separately reserved charge pairs.

The V7 factored SARSA variant computes each action value as the sum of four learned tables. The base key uses position, assigned service destination, carrying status, and packing status. The next two tables add either the 5-unit battery band or the peer position to that key. The fourth table uses both. The learner applies the one-step SARSA error `reward + γ × next action value − current action value` to all four components with relative weights 0.35, 0.55, 0.25, and 0.20, normalized by their sum. The effective learning rate also multiplies by `max(0.25, (1 + visits / 80)^−0.6)`, where visits counts updates to the full state–action pair for that robot. All components start at zero in the reported fit. The shared components let observations at one charge or peer position update values usable in other contexts.

| Reward component | V0–V5 defaults | V6 defaults | V7 defaults | Purpose |
| --------- | ----: | ----: | ----: | -------------------- |
| Valid completion credit | +100 | +50 | +50 | Give order completion a substantial positive signal. |
| Time cost | −0.20 | −0.20 | −0.20 | Discourage avoidable movements and waits. |
| Energy cost per unit | −0.05 | −0.05 | −0.05 | Favor lower modeled energy use. |
| Blocked-move cost | −1 | −1 | 0 | Penalize applicable blocked-move events when enabled. |
| Failure or depletion cost | −100 | −100 | −50 | Penalize the configured failure condition. |
| Correct pickup credit | 0 | 0 | 0 | Optional credit on the tick when the assigned item is first picked up, from V1 onward. |
| Packing completion credit | 0 | 0 | 0 | Optional credit on the tick when the required service finishes, from V3 onward. |
| Packing queue arrival credit | — | — | 0 | Optional credit once an order enters the V7 packing queue. |
| Return-to-charger credit | — | — | 0 | Optional credit once an AMR returns after staging, freeing it for a new job in V7. |
| Battery recharge credit | 0 in V2–V5 | 0 | 0 | Optional credit per unit of charge actually restored at a charger. |
| Episode top-up credit | 0 in V2–V5 | 0 | — | Optional credit per unit above the highest charge previously reached in the episode. |

The per-tick reward is the sum of applicable event credits and costs. Fleet training sums service credits across robots. If two robots pick up their assigned items on the same tick, the team receives twice the pickup weight. A correct pickup or finished packing job can earn its credit once per order. Waiting at the station and moving toward it do not earn service credit. The extra terms test whether credit for completed intermediate work helps learning when successful deliveries are rare. The original V0 example earns 100 and subtracts 2.80 for time and 0.70 for 14 energy units, giving 96.50 under the historical return leg. The original guided-DQN and V2 time-cost comparisons pertain to the pilot setup. [Controlled comparison design](#controlled-runs).

## 4.5 Evaluation rules and replication

| Measure | Calculation and unit | Scope |
| --------- | ------------------------ | ------- |
| Valid completion | Successful missions divided by frozen trials. V6 joint success requires two orders staged. | V0–V6 |
| Minimum-time match | Successful mission with elapsed ticks equal to matched reference ticks, divided by the stated number of trials. | Route and joint-route cases |
| Route time and energy | Elapsed ticks and synthetic energy units, with successful-case means labeled as such. | Mission analysis |
| Depletion, denials, stalls | Mission or event counts taken from the simulator's outcome and per-robot records. | Charging and fleet diagnostics |
| Throughput | Staged orders × 100 ÷ elapsed shift ticks. | V7 |
| Backlog and queue | Released minus staged at shift end, and total packing queue wait ticks per shift. | V7 |

In the scratch-only study a trial is one fresh simulator execution of a frozen policy on a specified case and evaluation seed. Each configuration trains one independent policy per training seed. Two policies tested on four cases each give eight trials on a standard V1–V7 panel. The V2 varied-charge panel uses eight cases per seed, and the final V7 check uses two reserved panels of four cases each. A reported failure remains a failure even if the training return improved. Website and local evaluation use the same phase checks and derive each evaluation seed from the configured training seed and case index. The paired pilot trials used separate, recorded protocols. [Run provenance](#run-provenance).

## 4.6 How each learner uses a transition

**Tabular Q-learning.** At a given state, the robot chooses among legal actions using its action values and the training exploration schedule. After taking an action, it updates the table entry towards the immediate reward plus the discounted largest value of a legal action in the next state. The next-state term drops out on termination. A learning rate of 1.00 assigns that estimated target directly. The historical V2 pilot used stocked-rack warm-up and copied values into charge-indexed entries. The scratch-only fits begin with the same initial action value throughout the table.

**Layout DQN.** The network has two 16-unit hidden layers and five action-value outputs. The replay buffer holds up to 5,000 transitions and scales rewards by 100 for the update. Training uses four sampled transitions every four interactions once 128 are available and refreshes the target network every 250 interactions. The historical DQN pilot used computed waypoint progress and charger feasibility, and the historical V5 comparison varied predicted denials and its exploration guide together. The scratch-only network receives observable state and legal-move indicators. It learns the action values from the observed reward and transitions.

**Local fleet PPO.** Each robot scores its legal actions using local per-action features and converts the scores into probabilities. Its own critic estimates value from local features. Both robots train on the same team reward. The implementation uses ten-episode rollouts, estimates advantages from the observed rewards and local values, and limits updates through the clipping rule. Frozen replay can choose the highest-probability action or sample the distribution. Both modes use the same motion resolver. This distinction matters in a shared aisle because a repeated highest-probability action can request the same contested move on successive ticks.

**Deterministic V7 dispatch.** The reference follows the same order release and assignment rules, charge conditions, and packing queue as the learned policy. At each tick it considers legal joint movements and selects a conflict-free pair by measured progress, with priority for taking a packed order to staging when applicable. A tie-break discourages waiting. Realized assignments may differ as the two movement policies return to charge at different times. The heuristic is a running operating comparison for the 80-tick shift. [Run settings and provenance](#run-provenance).

# 5. Part A — Identifying and Selecting Promising Models

## 5.1 Candidate models and justification

The scratch-only comparison shortlists Q-learning, SARSA, DQN, and PPO in every phase. The follow-ups test charge exposure, transferable observations, reward assignment, and checkpoint selection where the earlier runs showed failure. The table records the historical pilot's starting candidates and their operational references. The current follow-up results appear in [Section 6.4](#scratch-operations-follow-up).

| Phase | Requirement and candidate decision | Reference and evidence for selection |
| ------- | -------------------------- | ---------------------- |
| V0 | **Q-learning.** A fixed, discrete route supports an inspectable action-value table. | Shortest valid round trip. Check completion, ticks, and energy. |
| V1 | **Retain Q-learning.** Add item and pickup state while holding the route learner fixed. | Shortest valid pickup and delivery for each item. Check that incorrect service earns zero credit. |
| V2 | **Retain Q-learning.** Add observed charge and test whether the existing learner can learn to wait before departure. | Battery-aware route. Require valid delivery on full- and low-charge cases and inspect charging. |
| V3 | **Retain Q-learning.** Add service progress and test pickup, packing, and staging in the correct order. | Pack-aware route. Require valid staging and separate charge failure from service-sequencing failure. |
| V4 | **Propose DQN and retain Q-learning as comparator.** Train on geometry-derived inputs that can share information between floors. | Route per floor. Compare Q-learning and DQN on original-only training with matched ticks. Compare DQN training floors separately. |
| V5 | **Retain DQN.** Hold the learner family fixed while testing whether traffic information and guidance improve shared-aisle outcomes. | Matched traffic route. Check completion, reference time, denials, and stalls. |
| V6 | **Propose local PPO, retain fleet DQN as a comparison.** The action probabilities permit testing whether sampling breaks repeated movement conflicts between learning robots. | Joint route and matched replay cases. Check both-order completion, individual orders, denials, and stalls. |
| V7 | **Retain local PPO as the learned candidate.** Carry the V6 action design into a recurring workflow and compare against dispatch. | Deterministic dispatch under both workloads. Compare throughput, unfinished work, and packing queue time. |

**V4 changes the representation question.** V3 asks a robot to execute a fixed workflow on a fixed floor. V4 asks it to use that workflow where the aisle and station geometry differ. A table keyed by a layout and discrete state can represent every entry encountered in training, with limited direct reuse across floors. DQN shares parameters across layout-derived inputs. The original-only comparison measures the two available learning packages. The two DQN training conditions isolate the effect of access to a second training floor within that package.

**V6 changes the coordination question.** In V5 the second robot follows a script. In V6 both robots choose actions, so each helps create the other's congestion. PPO makes action sampling explicit. A sampled local decision can vary when two robots would otherwise repeat conflicting moves. The primary V6 test keeps the fitted actors fixed and compares sampled with greedy execution. The same-phase DQN comparison tests the predecessor as implemented under the two-robot workflow, with its own learning and exploration mechanisms. Report the exposure difference before drawing a learner conclusion.

## 5.2 Experimental setup and metrics

The reference and candidate face the same operational problem within each comparison. A change in stage definition across phases changes what counts as completion. Comparing the V0 completion percentage directly with V7's shift output would obscure that change. Match tick exposure for the V4 and V5 comparisons, equalize action-sampling counts for the V6 replay modes, and reuse the release case for the V7 dispatch pairing. For V0–V3, require a valid service sequence and analyze failures by item and charge. For V4–V5, require valid staging and then inspect route time and conflicts. For V6, keep individual orders alongside joint success. For V7, interpret throughput, backlog, and packing queue time as a group.

## 5.3 Baseline results and comparison

### Scratch-only study {#scratch-study}

The local runner uses the same Python configuration and learner code as Site version 27. The local and website API produced identical seeded episode histories in the parity test. The phase screen used 180 episodes per default fit, two development seeds, and two fresh confirmation seeds. Candidate reward changes used existing coefficients only. All four default learners tested the selected phase reward before learner tuning. The held-out comparison repeated the default, reward-only and tuned settings. Picks prioritize passing trials, completed orders, fewer depletions, fewer ticks, lower energy, and fewer traffic denials, in that order. A phase passes only when every held-out trial passes. V7 requires at least four orders staged in a shift, with zero depletions, blocked moves, and stalls. V0–V6 require mission completion with zero depletions, blocked moves, and stalls.

The service-reward follow-up uses the study panel on both the website and local runner. The browser parity check compared every trial and metric for a matched seeded V7 run with pickup weight 5 and packing weight 20. The [service-reward comparisons](#service-reward-comparisons) use fresh training seeds and test larger and smaller milestone weights.

| Phase | Top-ranked tuned configuration | Held-out passes | Mean orders completed |
| ----- | ------------------------------- | --------------- | --------------------- |
| V0 | Q-learning, tied with SARSA | 4/4 | 1.00 |
| V1 | Q-learning | 4/8 | 0.50 |
| V2 | DQN | 0/8 | 0.00 |
| V3 | DQN | 0/8 | 0.00 |
| V4 | DQN | 0/8 | 0.00 |
| V5 | PPO | 1/8 | 0.13 |
| V6 | DQN | 0/8 | 0.00 |
| V7 | PPO | 0/8 | 0.00 |

The 180-episode screen confirms V0 on its held-out starts. V1–V7 fell short of the phase criterion. In a diagnostic test using seeds 0–255 and cycling through the standard cases, uniformly random legal actions staged no orders in 256 V6 episodes. One of 256 V7 shifts staged one order. Fifty-two trials in each phase reached a pickup. These counts show how rarely the learners encounter a delivery reward early in training under the tested layouts and horizons.

Run settings, trial outcomes, training histories, and the simulator fingerprint are recorded in the `bmds2114-scratch-screen-20261208-*` CSVs and manifests in `download.csv`. The 25-episode smoke batch verifies the collection workflow. The following table records the historical pilot baseline.

| Baseline observation | Evidence | Consequence for the shortlist |
| ---------------- | ------------ | ------------------- |
| Q-learning matched the reference in all three hosted navigation trials and all six hosted stocked-item trials. | [V0](#evidence-v0) and [V1 frozen runs](#evidence-v1) | Keep Q-learning for controlled additions on the original floor. |
| Both low-charge refill references could finish after charging. The initial local Q-learning policies depleted on all six low-charge refill trials across V2 and V3. | [V2](#evidence-v2) and [V3 charge cases](#evidence-v3) | Test charge behavior before attributing failures to packing or replacing the learner. |
| In the V4 matched original-only comparison, Q-learning completed 0/12 original and 0/12 offset trials. DQN completed 4/12 and 3/12, respectively. | [V4 frozen cases](#evidence-v4) | Advance DQN to the training-floor comparison and retain the route reference. |
| In the V6 paired replay, sampled PPO reduced modeled movement denials and raised joint completion. | [V6 paired replay](#evidence-v6) | Carry sampled PPO into V7 as the candidate and keep dispatch as a comparator. |

## 5.4 Error, pattern, and feature analysis

The error categories are operational. A wrong-bay wait tests service gating. Depletion after a feasible missed charge tests charge-dependent decisions. An offset-floor timeout tests geometry and route transfer. Denials and stalls test repeated conflicts between requests. Unfinished work at shift end tests whether the movement policy and service system keep pace with release demand. Compare these categories within the scenarios that can produce them.

In the V4 pilot, the layout representation provided route progress relative to the current target. The extra training floor tested whether learning from varied route and station arrangements supported transfer. In the V5 pilot, two arrays recorded whether each proposed action would lead to denial of the learning robot or the scripted robot. Their removal alongside guide replacement changed the observations and the actions experienced during exploration. In the V6 pilot, all 12 carton-first trials failed and all 12 refill-first trials succeeded under greedy PPO. Sampled PPO staged both orders in 11/12 and 12/12, respectively. Grouping the results by item assignment exposed the failure concentration. [Case-level results](#appendix-c-case-level-measurements).

## 5.5 Shortlisting

Advance a configuration when it improves the required task outcome on matched cases, provides evidence across seeds, and has an identifiable operational explanation. At equal completion, examine route time, modeled energy, conflicts, and service load. A simpler learner remains justified when it repeatedly meets the reference and the next phase can extend its observation without consuming the experiment's ability to isolate the changed requirement. Part B gives the phase-specific decisions and records where deployment-relevant confirmation remains open.

# 6. Part B — Refining the Model / System

## 6.1 Refinement strategy

The browser study establishes first-pass behavior using the same fixed-reward-first sequence in all eight phases. The controlled batches then address the findings that affect a decision. V2 tests a reward coefficient and discount factor after diagnosing a charging failure. V3 tests whether the extended fixed-tick protocol carries forward to packing. V4 changes training-floor exposure, V5 ablates traffic information and exploration guidance, V6 changes frozen action selection and tests an additional learner, and V7 extends the operational baseline to every matched release case. The main decision measures are valid completion for missions and throughput with backlog for shifts. Section 6.2 shows how each of the seven steps was handled in each phase.

## 6.2 Step-by-step results by phase

### V0 Navigation

1. **Verify.** In the historical configuration, the loaded robot started at B6, dropped off at I6, and completed on return to B6. The shortest reference reached I6 at tick 7 and returned at tick 14. See [Figure 1(a)](#fig-fixed-floor).
2. **Train.** Train Q-learning for 1,500 episodes at each of seeds 17, 42, and 73. The live runs used 61,895, 60,981, and 59,986 ticks, respectively.
3. **Diagnose.** The three runs completed 1,248, 1,272, and 1,257 training episodes. Each frozen policy completed in 14 ticks and used 14 energy units. The local three-seed replication also matched the reference in 3/3 trials.
4. **Reward.** Retain the baseline weights. Each frozen run achieved the fixed-case benchmark.
5. **Shortlist.** Keep Q-learning. The reward stayed fixed, so the conditional recheck did not trigger.
6. **Hyperparameters.** Keep the defaults at the measured route benchmark.
7. **Frozen decision.** Preserve the hosted round trip as the historical fixed-floor benchmark. Run a fresh frozen comparison against the current one-way reference before carrying the findings forward.

**Evidence.** [Appendix C.1 shows training and frozen route results by seed](#evidence-v0).

### V1 Stocked racks

1. **Verify.** Use the same floor with a carton and refill bay. In the direct checks, waiting at the wrong bay left the tote empty and arriving at the dock empty did not complete the order. See [Figure 1(b)](#fig-fixed-floor).
2. **Train.** Keep Q-learning and use 1,500 episodes at each of seeds 17, 42, and 73. The live training totals were 58,984, 58,758, and 57,945 ticks, with 1,260, 1,271, and 1,275 completions.
3. **Diagnose.** All six live and all six local frozen cases matched their route references. In the seed 73 refill trace, the robot reached bay B at H9 on tick 9, picked on tick 10, and delivered at I6 at tick 14 using 13.2 energy units.
4. **Reward.** Retain the reward. Both item cases achieved valid completion and the failure checks verified the service rules.
5. **Shortlist.** Keep Q-learning for the charging extension. The conditional reward recheck did not trigger.
6. **Hyperparameters.** Keep the defaults for the stocked-item panel.
7. **Frozen decision.** Use both item routes as controls for testing the new charge decision. For warehouse operations, this illustrates that inventory checks and order identity must be enforced even when route performance is good.

**Evidence.** [Appendix C.2 shows item-specific frozen results and service checks](#evidence-v1).

### V2 Charging dock

1. **Verify.** Evaluate carton and refill with 14 or 12 starting units. The low-charge refill reference waits at home for two charging ticks, delivers at tick 16, and ends with 0.8 units. See [Figure 1(c)](#fig-fixed-floor).
2. **Train.** The live Q-learning run at seed 42 used 750 V1 warm-up and 750 target episodes, for 43,817 total ticks. It delivered in 93/750 target training episodes. Repeat that two-stage procedure locally with three seeds.
3. **Diagnose.** The live frozen policy delivered 3/4. It skipped charging for the low-charge refill and depleted at tick 15. Local replication delivered 8/12 overall, including 6/6 full-charge and 0/3 low-charge refill. Extend the V2 target protocol to 24,000 ticks per seed and schedule exploration against consumed ticks. At that budget, the development default completed 12/12 and matched every reference.
4. **Reward.** Lower the explicit time cost from 0.20 to 0.05 while preserving the learner, initialization, and target tick budget. Test whether making waits cheaper improves the low-charge refill without sacrificing full-charge completion. The change matched the default at 12/12 and 3/3 on the low-charge refill. Keep the original cost.
5. **Shortlist.** The reward stayed fixed. The conditional SARSA update check was therefore skipped.
6. **Hyperparameters.** Hold the fixed reward and warm start constant. Increase the target discount factor from 0.85 to 0.95 to test whether weighting later completion more heavily helps. Completion fell to 6/12, with only 1/3 low-charge refill and 1/12 minimum-time matches. Retain 0.85.
7. **Frozen decision.** Retrain the selected default settings under the extended protocol at seeds 101, 137, and 181. The three frozen policies completed and matched minimum time in 12/12, including all three low-charge refills with two charging ticks each. The route rules and capacities stayed fixed. The improvement from the shorter protocol involves both additional target ticks and a tick-based exploration schedule. Treat the result as repeatability for the tested charge cases.

| Frozen panel | Overall completion | Low-charge refill | Minimum-time match |
| ------------- | ---: | ---: | ---: |
| Three-seed replication, 750 target episodes | 8/12 | 0/3 | 8/12 |
| Development, 24,000 target ticks, default | 12/12 | 3/3 | 12/12 |
| Development, lower time cost | 12/12 | 3/3 | 12/12 |
| Development, higher discount | 6/12 | 1/3 | 1/12 |
| Independent seeds, 24,000 target ticks, default | 12/12 | 3/3 | 12/12 |

For dispatch, the failure trace marks departure readiness as a measurable constraint. A route known to be feasible after charging can fail if the robot leaves too early. The charging rule should be checked at the relevant starting charges before evaluating downstream station use.

**Evidence.** [Appendix C.3 shows charge cases, intervention results, and confirmation](#evidence-v2).

### V3 Pack and stage

1. **Verify.** Require one packing service tick before staging. The direct simulator check confirmed that an unpacked order at the staging cell did not complete. The low-charge refill route reference charged twice and staged at tick 19. See [Figure 1(d)](#fig-fixed-floor) for the station sequence illustrated by the carton reference.
2. **Train.** Keep Q-learning. The live run used 750 pack-and-stage warm-up episodes without battery limits and 750 target episodes. It staged 73/750 target training orders, with 50,974 warm-up plus target ticks. Repeat the setup across the three development seeds.
3. **Diagnose.** The live policy staged 3/4 and matched minimum time in 2/4. It picked up the low-charge refill, skipped charging, and depleted at tick 26. The local replication staged 7/12, including 6/6 full-charge and 0/3 low-charge refill. Applying the V2 fixed-tick protocol to V3 raised staging to 10/12, all at minimum time, with 4/6 low-charge completions. One low-charge carton and one low-charge refill depleted without charging.
4. **Reward.** Keep the fixed weights in the protocol transfer. The remaining cases still expose a charge failure, and the direct staging check verified the service requirement.
5. **Shortlist.** The reward stayed fixed. Keep Q-learning for the fixed-floor packing comparison.
6. **Hyperparameters.** Use the default settings in the extended run. The remaining low-charge cases warrant a targeted development comparison after the training exposure and charge-case frequency are specified.
7. **Frozen decision.** Retain the extended protocol as the stronger recorded V3 configuration. Confirm it on independent seeds and the foundation capacity before drawing a general packing conclusion. For operations, measure the battery condition before interpreting a failure as a packing bottleneck.

::: {#fig-charging-traces}
![Figure 5. Low-charge refill replays for seed 42 in the initial local V2 and V3 runs. The reference charges for two ticks and completes each task. The corresponding learned policies skip charging and deplete.](figures/follow-up-charging.png){width=5.7in}
:::

**Evidence.** [Appendix C.4 shows the packing gate, charge cases, and fixed-tick results](#evidence-v3).

### V4 Multiple layouts

1. **Verify.** Use item-by-charge cases on the original and offset cross-aisle floors. The mixed training set comprises the original and parallel-aisle floors. The route reference runs on the evaluated floor. See [Figure 2(a–c)](#fig-layout-transfer).
2. **Train.** The initial live DQN comparison used 500 episodes per condition at seed 42. Original-only training used 26,149 ticks and mixed-floor training used 20,705. The additional v15 Q-learning run used the original floor, 500 episodes, and 11,723 ticks. The local follow-up matched all three configurations at 24,000 ticks per seed.
3. **Diagnose.** The two initial live DQNs each staged 2/4 on the original floor and 0/4 on the offset floor. The v15 Q-learning run depleted in all 500 training episodes and in all four frozen cases on each tested floor. In the controlled follow-up the original-only DQN completed 4/12 original and 3/12 offset trials, compared with 0/12 on each floor for Q-learning. Mixed-floor DQN reached 12/12 original and 8/12 offset trials.
4. **Reward.** Keep the defaults during the learner-package and floor-exposure comparisons. Progress shaping in DQN is part of its configured implementation.
5. **Shortlist.** No reward-triggered recheck was necessary. The matched original-only comparison advanced the tested DQN package and the same-learner comparison advanced mixed-floor training for the next layout test.
6. **Hyperparameters.** Keep learner settings fixed within the DQN floor comparison. Future setting choices should use development floors before testing on a freshly reserved floor.
7. **Frozen decision.** The offset floor tested transfer beyond training. Its earlier inspection limits independent confirmation. Reserve a further floor before claiming transfer. For operations, validate a new aisle and station arrangement before releasing the policy into it.

| Condition, 24,000 ticks per seed | Original completion | Offset completion | Offset successes by seed 17 / 42 / 73 |
| --------------- | ---: | ---: | ---: |
| Q-learning, original only | 0/12 | 0/12 | 0 / 0 / 0 |
| DQN, original only | 4/12 | 3/12 | 2 / 0 / 1 |
| DQN, original and parallel | 12/12 | 8/12 | 4 / 2 / 2 |

The mixed-floor configuration completed more cases and incurred four offset-floor timeouts. It matched the reference in 8/12 original and 6/12 offset trials. The successful original-only DQN trials all matched the reference. Increased completion with some slower routes is the relevant trade-off. Keep timeout counts and reference matches visible alongside total completion.

**Evidence.** [Appendix C.5 shows live and matched transfer results by floor](#evidence-v4).

### V5 Shared aisles

1. **Verify.** On the original floor, evaluate both items and charges with replenishment released at tick 7 or 10. Apply the same traffic timing and movement resolver to the evaluated policy and reference. See [Figure 3(a)](#fig-shared-floors).
2. **Train.** The live DQN used 500 episodes at seed 42, staged 196 training orders, and consumed 20,596 ticks. For the controlled comparison, train the full traffic configuration and an ablation at 24,000 ticks each for the three seeds.
3. **Diagnose.** The live policy matched the reference in all four successes out of eight trials. The other four depleted. The controlled full configuration completed 13/24; the ablation completed 24/24. It retained input width and traffic mechanics, zeroed ten traffic features, and used the base guide in place of the traffic-aware exploration guide. Reference matches were 13/24 and 22/24, respectively.
4. **Reward.** Keep the reward fixed while testing the combined observation and guide change.
5. **Shortlist.** The reward stayed fixed. Retain both configurations for a separated feature-and-guide comparison if the traffic question is pursued.
6. **Hyperparameters.** Hold the DQN settings fixed so the test compares the two stated observation-and-guide configurations.
7. **Frozen decision.** Prefer the simpler input-and-guide configuration for this tested traffic panel. Confirm on other traffic patterns and a separated ablation before changing the feature design permanently. Continue using the simulator’s collision and priority rules in either condition.

| V5 configuration | Seed 17 completed / 8 | Seed 42 completed / 8 | Seed 73 completed / 8 | Total matched reference |
| -------- | ---: | ---: | ---: | ---: |
| Full traffic features and guide | 8 | 5 | 0 | 13/24 |
| Zeroed traffic features and base guide | 8 | 8 | 8 | 22/24 |

The live low-charge refill trace shows the policy and reference both staged at tick 19 with zero policy denials or stalls. Across all local trials the full and ablated configurations recorded five and six primary robot denials, respectively, and seven and five stall ticks. The full configuration had seven depletions and four timeouts. These outcomes provide more evidence about the completion gap than the small difference in observed denials. The repeated ablation estimates the net change for the specified training system and traffic schedule.

**Evidence.** [Appendix C.6 shows matched outcomes and failures by release tick](#evidence-v5).

### V6 Two learning robots

1. **Verify.** Assign one order per robot, require both to stage for joint success, and evaluate eight cases per seed. The displayed joint reference for two low-charge robots staged both orders at tick 17. See [Figure 3(b)](#fig-shared-floors).
2. **Train.** The live local PPO run used 1,500 episodes and 37,068 ticks and staged both orders in 1,300 training episodes. Repeat local PPO across three seeds. Fit a fleet DQN comparison with the same episode count, seeded case generator, and case panel.
3. **Diagnose.** The live sampled and greedy modes completed 27/32 and 4/8 respectively, using unequal counts. In the local paired test, sampled PPO completed 23/24 and greedy PPO 12/24. Individual orders staged were 47/48 and 24/48. Summed denials were 58 and 825. Summed stall ticks were 34 and 414. Both modes used the same frozen actors. Greedy fleet DQN staged both orders in 6/24.
4. **Reward.** Keep the team reward fixed while isolating execution mode. The large difference from identical actors directs the diagnosis toward action selection and repeated conflicts.
5. **Shortlist.** The reward stayed fixed. Use the matched replay comparison to choose the sampled PPO execution candidate, and use same-phase fleet DQN to assess the predecessor under the shared task.
6. **Hyperparameters.** Keep the local PPO settings fixed. Sampling is an execution choice applied to the trained actor probabilities.
7. **Frozen decision.** Carry sampled PPO into V7 for comparison with dispatch. A task with more robots, other conflict rules, or a different critic requires its own paired evaluation. Continued reference comparison is especially important where one robot's failure can end the mission.

| Configuration | Joint successes by seed 17 / 42 / 73 | Joint success | Individual orders | Denials | Stall ticks |
| -------- | ---: | ---: | ---: | ---: | ---: |
| PPO sampled | 8 / 8 / 7 | 23/24 | 47/48 | 58 | 34 |
| PPO greedy | 4 / 4 / 4 | 12/24 | 24/48 | 825 | 414 |
| DQN greedy | 0 / 6 / 0 | 6/24 | 26/48 | 0 | 0 |

The displayed live trace illustrates the conflict diagnosis. With the carton assigned to AMR 1 and 19/21 units per robot, the sampled policy and joint reference both staged at tick 17. The greedy policy depleted at tick 40 in that case. The paired batch shows that the replay-mode difference holds across the tested seeds and assignments.

The DQN had zero denied moves and stall ticks but timed out in 14/24 trials and depleted in 4/24. This shows why fewer denials alone cannot determine whether a fleet configuration is useful. At equal episode counts, DQN used 70,345–94,079 training ticks per seed and PPO used 37,068–38,767. The predecessor comparison supports advancing the observed sampled PPO package under this episode protocol. The same-policy replay supplies the controlled evidence for sampling, and a learner-only comparison would require stronger controls over interaction exposure and training design.

**Evidence.** [Appendix C.7 shows results by assignment and charge](#evidence-v6). [Appendix B.2 traces the PPO totals back to the paired results](#worked-audit).

### V7 Continuous fulfillment

1. **Verify.** Run 80-tick shifts under the paced six-order and burst twelve-order release schedules. Use the same initial item, assignment rules, movement rules, and packing service for each learned-policy and dispatch pairing. See [Figure 3(c)](#fig-shared-floors).
2. **Train.** The initial site trained local PPO for 1,500 shifts and 120,000 ticks at seed 42. Mean staged counts were 3.36 over 739 paced training shifts and 3.40 over 761 burst training shifts. Train local PPO across three seeds using the same shift budget per seed.
3. **Diagnose.** In the selected live traces PPO and dispatch each staged 4/6 paced and 4/12 burst. Across the full local pairing, PPO averaged 4.53 and 4.43 orders per 100 ticks in paced and burst, compared with 5.00 for dispatch in both workloads. Dispatch staged at least as many orders in every pairing. PPO ended with higher mean unfinished work in both workloads.
4. **Reward.** Keep the shift reward fixed for the matched dispatch comparison. Use throughput and unfinished work to decide whether an eventual reward test addresses the limiting operation.
5. **Shortlist.** Keep deterministic dispatch as the tested operating reference. The reward stayed fixed, so no conditional retraining of competing learners was needed.
6. **Hyperparameters.** Use the V6 PPO settings for the shift experiment. Any additional search would need a new development workload and evidence that an adjustment targets the routing, charging, or queue behavior exposed in replay.
7. **Frozen decision.** Adopt dispatch as the benchmark for the tested workloads. Reserve new order streams and service conditions for broader confirmation. The higher burst backlog warrants planning for unfinished work even when measured throughput remains similar.

| Workload | Paired policy trials | PPO / dispatch orders per 100 ticks | PPO / dispatch end backlog | PPO / dispatch queue ticks per shift |
| ------- | ---: | ------: | ------: | ------: |
| Paced, six orders | 24 | 4.53 / 5.00 | 2.38 / 2.00 | 8.83 / 8.50 |
| Burst, twelve orders | 24 | 4.43 / 5.00 | 8.46 / 8.00 | 7.50 / 8.50 |

Each workload uses two first-item cases, three trained policies, and four sampled executions per policy and case. The dispatch values repeat for the corresponding deterministic case. The burst PPO queue total is lower even as it stages fewer orders and leaves more work unfinished. A lower queue total can accompany fewer orders reaching packing. Interpret it with throughput and backlog.

**Evidence.** [Appendix C.8 shows paired dispatch results by workload and first item](#evidence-v7).

The scratch-only follow-up uses the same throughput target and passes all reserved cases with [factored SARSA and development checkpoint selection](#v7-passing-configuration).

## 6.3 Robustness, efficiency, and scalability

The study tests different forms of robustness. The scratch-only V2 follow-up varies training randomness, held-out initial charge, and assigned SKU. V4 varies the training floors and checks transfer to an evaluated layout that was absent from training. V5 varies when replenishment starts. V6 varies the item assignment and two battery settings. The scratch-only V7 follow-up varies the arrival schedule and first item on two reserved panels. These tests establish which changes survive the recorded variation and identify where facility or larger-fleet evidence is still needed.

Batched training and evaluation automate seed, case, and exposure controls and write per-trial outputs for inspection. Website replay retains the chronological behavior a summary count hides. Route ticks are environment time, and system performance is measured here by modeled moving, staging, and queue behavior. The study did not benchmark training wall-clock time, memory, inference latency, or fleets larger than two robots.

## 6.4 Before-and-after comparisons

The table shows the scratch-only screen for the top-ranked learner in each phase. Every comparison uses matched confirmation seeds and cases. “Tuned” includes the tested change in episode budget or starting-charge protocol when development selected it.

| Phase | Learner | Default | Reward only | Tuned | Change selected in development |
| ----- | ------- | ------- | ----------- | ----- | ------------------------------ |
| V0 | Q-learning | 4/4 | 4/4 | 4/4 | Defaults |
| V1 | Q-learning | 4/8 | 4/8 | 4/8 | Defaults |
| V2 | DQN | 0/8 | 0/8 | 0/8 | Defaults |
| V3 | DQN | 0/8 | 0/8 | 0/8 | Minimum exploration 0.10, decay fraction 0.60 |
| V4 | DQN | 0/8 | 0/8 | 0/8 | Low-charge training |
| V5 | PPO | 0/8 | 0/8 | 1/8 | Energy cost 0.075 and 540 episodes |
| V6 | DQN | 0/8 | 0/8 | 0/8 | Minimum exploration 0.20, decay fraction 0.90 |
| V7 | PPO | 0/8 | 0/8 | 0/8 | Actor learning rate 0.004 and five episodes per update |

The follow-up raised the default budget to 480 episodes for V1–V7. It used development seeds 6201 and 6213 and confirmation seeds 7203 and 7209. Each provisional leader tested double the existing delivery reward and half the existing failure cost in separate fits. The confirmation tests included alternate starts or charge conditions, the offset floor in V4, the held-out replenishment timing in V5, mixed starting charge in V6, and one-tick-later releases after tick zero in V7. The alternate cases and seeds limit direct comparisons with the 180-episode screen.

| Phase | Learner | Default | Reward only | Tuned | Change selected in development |
| ----- | ------- | ------- | ----------- | ----- | ------------------------------ |
| V1 | Q-learning | 8/8 | 8/8 | 8/8 | Defaults |
| V2 | PPO | 0/8 | 0/8 | 2/8 | 1,440 episodes |
| V3 | DQN | 0/8 | 0/8 | 0/8 | Failure cost 50, minimum exploration 0.10, decay fraction 0.60 |
| V4 | DQN | 0/8 | 0/8 | 0/8 | Minimum exploration 0.20, decay fraction 0.90 |
| V5 | DQN | 0/8 | 0/8 | 0/8 | Low-charge training, minimum exploration 0.20, decay fraction 0.90 |
| V6 | PPO | 0/8 | 0/8 | 0/8 | Low-charge training, actor learning rate 0.004, five episodes per update |
| V7 | PPO | 0/8 | 0/8 | 0/8 | Actor learning rate 0.004 and five episodes per update |

V2 PPO's improvement coincided with the larger budget. In V7, tuned PPO made two pickups across eight shifts, completed no packing jobs, and staged no orders. Its default configuration averaged 2.5 stalls per shift, compared with 15 after tuning. Neither configuration depleted a battery. The reference dispatcher staged four orders with zero depletions and stalls in each of the four V7 confirmation cases. The local outputs use the prefix `bmds2114-scratch-retry-20261208-*`.

### Service-reward follow-up {#service-reward-comparisons}

The screen used a 180-episode default fit, development seeds 6301 and 6313, and confirmation seeds 7303 and 7309. The provisional leader tested pickup credits of 5, 20, and 60. In packing phases the corresponding packing credit was also enabled. These magnitudes cover a small milestone credit through a credit on the scale of fleet delivery. All four learners then received the phase reward selected on development cases. The replication confirmation panel was run with new seed pairs and fixed prior selection rules. The eligibility checks and warehouse rules were the same across configurations.

| Phase | Highest-ranked tuned learner | Default | Reward only | Tuned | Selected pickup / packing credits |
| ----- | ---------------------------- | ------- | ----------- | ----- | --------------------------------- |
| V0 | Q-learning | 4/4 | 4/4 | 4/4 | 0 / 0 |
| V1 | PPO | 4/8 | 5/8 | 6/8 | 0 / 0 |
| V2 | DQN | 0/8 | 0/8 | 0/8 | 0 / 0 |
| V3 | DQN | 0/8 | 0/8 | 0/8 | 0 / 0 |
| V4 | DQN | 0/8 | 0/8 | 0/8 | 0 / 0 |
| V5 | DQN | 0/8 | 0/8 | 0/8 | 20 / 20 |
| V6 | PPO | 0/8 | 0/8 | 0/8 | 0 / 0 |
| V7 | PPO | 0/8 | 0/8 | 0/8 | 20 / 20 |

In V5 the tested +20 service setup reduced mean development depletions for DQN from 0.625 to 0.375 per trial. The reward-only policy increased mean confirmation depletions from 0.125 to 0.50, and no policy delivered an order. In V7 the selected reward reduced development stalls from 2.25 to zero per shift while staging no orders in either condition. That trade-off illustrates why the ranking requires valid completions before efficiency. The evidence is in `download.csv/bmds2114-service-screen-20261208-*`.

The wider follow-up used 320 episodes per default fit, development seeds 6401 and 6413, and confirmation seeds 7403 and 7409. It tested pickup and packing separately to isolate their contribution. The additional tuning examined optimistic initialization and a longer discount horizon for tabular methods, longer exploration decay and a lower final exploration rate for DQN, and smaller actor updates with a longer discount horizon for fleet PPO. Single-robot PPO tested 640 and 960 episodes. The confirmation cases matched those used in the service-reward screen, with fresh training seeds.

| Phase | Highest-ranked tuned learner | Default | Reward only | Tuned | Selected pickup / packing credits |
| ----- | ---------------------------- | ------- | ----------- | ----- | --------------------------------- |
| V1 | PPO | 7/8 | 7/8 | 8/8 | 0 / 0 |
| V2 | PPO | 0/8 | 0/8 | 2/8 | 60 / 0 |
| V3 | DQN | 0/8 | 0/8 | 0/8 | 0 / 0 |
| V4 | DQN | 0/8 | 0/8 | 0/8 | 5 / 5 |
| V5 | DQN | 0/8 | 0/8 | 0/8 | 0 / 20 |
| V6 | PPO | 0/8 | 0/8 | 0/8 | 0 / 0 |
| V7 | PPO | 0/8 | 0/8 | 0/8 | 0 / 20 |

V1 PPO passed at 960 episodes with both service credits set to zero. In V2, the 640-episode PPO configuration with a +60 pickup credit passed both higher-charge trials at seed 7403. Seed 7409 passed none. All four low-charge trials depleted. The reward-only V2 configuration passed zero trials, so the two passes do not isolate an effect of adding the credit. The two production website fits reproduced the local per-seed counts of 2/4 and 0/4. V2–V5 were feasible on every confirmation case under the route reference. In V7, tuned PPO achieved one pickup and no completed packing jobs across eight confirmation trials. Dispatch staged four orders with zero depletions and stalls on each of the four matched schedules.

The wider evidence is in `download.csv/bmds2114-service-wide-20261208-*`. The two service-reward rounds contain 968 unique fits and 4,184 recorded trial rows, including matched rows reused for identical settings across stages. Both used simulator SHA-256 `f791ac0693c4c233fe95c6ba5b4cd08a30a66bf16c749cab23e6eaeb790bc606`. The Site v28 source commit is `17177f75c00211fcef7bb53448e07e5d47bafb02`.

The targeted charging diagnostic examined PPO in V2 and V3. It crossed 1,200 and 2,400 episodes with six combinations of starting charge and reward weights. The reward options included default weights, credits of 60 for completed service events, increased completion and failure weights, and higher service and completion weights in the low-charge protocol. Each configuration used development seeds 6601 and 6613. A single configuration per phase was selected on the development panel and compared with the same episode budget under default rewards on the replication panel using seeds 7603 and 7609.

| Phase | Selected training settings | Matched default | Selected | Selected low-charge passes |
| ----- | -------------------------- | --------------- | -------- | -------------------------- |
| V2 | 2,400 episodes, full charge, +60 pickup | 2/8 | 3/8 | 0/4 |
| V3 | 1,200 episodes, full charge, +60 pickup and +60 packing | 0/8 | 1/8 | 0/4 |

The selected configurations passed only higher-charge cases. The targeted diagnostic narrows the remaining problem to generalizing across starting charge and completing the service sequence under battery constraints. It tests one learner, and neither configuration meets the phase acceptance rule. The manifests, CSV records, and per-seed reproduction files are in `download.csv/bmds2114-charge-screen-20261208-*`.

Site v29 reproduced the local seed 7603 confirmation counts by retraining the imported configuration from scratch and using its stored replication panel. V2 passed 2/4 and V3 passed 1/4. The browser smoke checks also validated exact V7 episode exports and frozen-trial JSON after reimporting and retraining. Site v29 uses source commit `b32703218bced4bbcb1b2c6a9b083bb7ef7eeb5b` and the same simulator fingerprint as the wider service-reward round.

### V2 state and charge-exposure diagnostic

The mixed-start screen held the service reward weights fixed while comparing charge band widths. The best development setting passed 8/8 on standard charges and then 5/8 on the original shifted-charge confirmation panel. The next round crossed eight band widths with four learner settings, using seeds 6907 and 6911 on development charges of 13, 18, 43, and 48 units. The winner passed 16/16 in development and ranked first on the operational tie rules. This focused follow-up uses Q-learning and SARSA. The earlier four-learner results remain the broader comparison.

The selected SARSA configuration used 2,900 episodes, varied training charge, 4-unit charge bands, learning rate 0.25, discount 0.99, minimum exploration 0.05, decay fraction 0.8, and initial action values of zero. Completion earned +200 and pickup +30. Time, energy, blocked and failure costs used weights 0.20, 0.05, 1 and 75. The frozen policies trained on fresh seeds 7901 and 7907 delivered both SKU types from all four held-out charges (11, 17, 41, and 49 units) for **16/16** passes, averaging **20.38 ticks** and **17.48 energy units**. They also passed **8/8** on the original replication charges of 14 and 47 units. Default and reward-only SARSA passed 0/16. The tuned exact-charge controls with full and varied starts each passed 1/16. The matched varied-start comparison supports the benefit of grouping charge readings in this study.

The fit and trial files are under `download.csv/bmds2114-varied-charge-20261208-v2-*`. The reproduction files for simulator `f2cd8acf8c78` include both evaluation panels for each seed. A repeat using the dashboard's ten-episode batches matched every trial record. The production v31 browser retrained seed 7901 and reproduced all eight trial records from the varied-charge panel. Select **Configure → Reproduce a study run**, paste the per-seed JSON, start training, and run **Study evaluation** on the imported panel.

### V3–V6 scratch operations follow-up {#scratch-operations-follow-up}

The V3 screen trained each learner for 4,800 episodes per fit. Development used seeds 9263 and 9277 and both orders across five initial charges. The selected recipes were fixed before confirmation on seeds 9413 and 9421. Each frozen confirmation policy attempted both orders at 11, 17, 41, and 49 units. Those charges were excluded from varied-charge training. A passing trial completed the mission with zero battery depletions, blocked moves, and stalls.

| V3 configuration | Default passes | Reward-only passes | Tuned passes | Mean ticks, tuned successful trials |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0/16 | 2/16 | 13/16 | 25.08 |
| SARSA | 0/16 | 3/16 | 16/16 | 23.38 |
| DQN | 0/16 | 0/16 | 0/16 | — |
| PPO | 0/16 | 7/16 | 16/16 | 26.13 |

The first 2,400-episode Q-learning confirmation passed 7/8 and recorded one low-charge REFILL depletion. At 4,800 episodes, the selected SARSA and PPO recipes both passed the new panel. They used a delivery credit of 200, pickup credit of 30, packing credit of 60, time cost of 0.20, energy cost of 0.05, blocked-move cost of 1, and failure cost of 75. SARSA used 4-unit charge bands, learning rate 0.20, discount 0.995, exploration floor 0.025, exploration decay fraction 0.65, and initial action values of zero. PPO used 6-unit charge bands and the packaged single-robot PPO settings. Of these two all-check configurations, SARSA used fewer ticks and less energy per trial, averaging 18.38 energy units versus 21.13 for PPO.

**V4 · Layout transfer.** The generated-floor screen selected compact PPO after measuring transfer on the parallel-aisle development floor. The first frozen offset cross-aisle panel yielded 14/16 passes for PPO, 7/16 for SARSA, and 2/16 for Q-learning. The two PPO failures occurred on seed 9421 when REFILL started at 11 and 17 units. Both episodes picked up the item and then depleted before packing. The reported transfer result includes both item assignments and both the low- and high-charge groups.

A separate factored PPO fit also reached 14/16 using two fresh training seeds and starting charges of 13, 19, 45, and 48 units. The 24,000-episode extension with a 75% probability of a low-charge start passed 10/16 on the same case matrix with two additional training seeds. The fixed comparison fit both default and reward-only PPO for the same budget and each passed 0/16. The extended fit sometimes cycled at the charger and sometimes left with too little charge to finish packing. The V4 evidence shows sensitivity to training seeds and floor geometry.

The first offset-floor follow-up passed 24/32 trials. Both fits passed every high-charge trial. The fit from seed 9547 missed all eight low-charge trials, while seed 9551 passed all 16. The next screen varied the charging reward to favor useful top-ups. Two factored PPO recipes passed all 32 development trials. The selected recipe averaged 23.25 ticks against 24.00 for the other recipe, so the time tie rule selected it before energy was considered.

The selected configuration trained for 16,000 episodes per fit with 7-unit charge bands and varied starts drawn from the low-charge group with probability 0.75. PPO used a discount of 0.99, actor and critic learning rates of 0.25 and 0.20, GAE of 0.95, clipping of 0.20, and four update epochs. The reward credited delivery, pickup, and packing by 200, 30, and 60. It credited 2 per unit added above the episode's previous peak charge. Replacing charge already spent earned zero. Time cost 0.75 per tick, energy cost 0.15 per unit, a blocked move cost 1, and failure cost 150.

With the recipe fixed, seeds 9577 and 9587 each passed all 16 trials across the two offset floors, both orders, and initial charges of 13, 19, 45, and 48 units. Both exact floor geometries and the four initial charges were excluded from training. The reward search used this same evaluation case matrix with earlier fits, so the final test confirms reproducibility across new training seeds on those cases. The tuned policy passed **32/32** with mean completion time of 26.44 ticks, energy of 17.19 units, and zero depletions, blocked moves, stalls, or denials. Default PPO and reward-only PPO each passed **0/32** under the matched budget, seeds, and evaluation cases.

**V5 · Scripted replenishment traffic.** Q-learning passed 28/32 on the first reserved timing panel and 31/32 on the second. On the second panel SARSA passed 31/32 and PPO passed 30/32. The four failed trials in that round involved CARTON at 18 charge units when replenishment released at tick 12. A subsequent development screen tested energy recovery credits on top of the compact traffic state. With weights fixed before confirmation, Q-learning trained for 11,000 episodes per seed and passed **32/32** trials at held-out release ticks 5 and 13 and charges 13, 19, 45, and 48. Its two training seeds were 9473 and 9479. Default and reward-only Q-learning passed 0/32 and 2/32. The tuned policy averaged 29.91 ticks and 25.18 energy units and had four total movement denials with zero stalls, depletions, or blocked moves.

**V6 · Two learning robots.** Q-learning passed 13/16 and SARSA passed 11/16 on the first reserved panel after switching to individual rewards and development checkpoint selection. The recharge-credit follow-up used fresh training seeds 9449 and 9461. Each frozen policy faced both order assignments on both mixed-charge orientations with the pairs 14/43 and 18/47 units. The selected Q-learning configuration trained for 12,000 episodes per seed and passed **16/16** with both orders staged, averaging 38.88 ticks and 49.61 energy units with zero depletions, blocked moves, stalls, or denials. Default and reward-only Q-learning passed 0/16 and 2/16. SARSA passed 12/16 with the same follow-up training budget.

V5 and V6 used a delivery credit of 200, pickup credit of 30, packing credit of 60, recharge credit of 0.5 per unit restored, time cost of 0.5, energy cost of 0.05, blocked-move cost of 1, and failure cost of 100. Both selected Q-learning recipes used zero initial action values, discount 0.995, and minimum exploration 0.01. V5 used 6-unit charge bands, learning rate 0.20, and exploration decay fraction 0.60. V6 used 5-unit charge bands, learning rate 0.18, and exploration decay fraction 0.55. V6 additionally used independent varied starting charges, individual event rewards, the compact peer state, and development checkpoint selection. Confirming these recipes establishes passing configurations under the stated cases and tuning effort.

The phases used progressively different follow-up searches. Each reported recipe passed its phase's operational criteria over the stated cases and training seeds. The search effort and state representations differed across learners, which limits claims of algorithm superiority.

The native Python 3.13.9 rerun used dashboard-style batches of ten episodes and reproduced the eight policy hashes and all 96 evaluation records. A local rerun with the website's Pyodide 314.0.8 runtime also passed all 96 trials. V3, V5, and V6 matched the native policy hashes and trial records. In V4, Pyodide selected episodes 14,250 and 11,250 for seeds 9577 and 9587, compared with episodes 15,750 and 9,750 in native Python. All 32 V4 trials passed in both runtimes. Pyodide V4 averaged 21.25 ticks and 16.25 energy units. The signed-in website reproduced seed 9577's 16/16 result and episode 14,250 checkpoint.

The local trial, run, training, summary, and manifest files are in `download.csv`. The final result families are `bmds2114-v3-locked-operations-*`, `bmds2114-v4-ppo-offset-transfer-charging-*`, `bmds2114-v5-q_learning-traffic-validation-*`, and `bmds2114-v6-q_learning-operations-replication-*`. For the website, load the per-seed file matching `bmds2114-v[3456]-pyodide-8e449a5c8dc0-reproduce-seed-*.json` through **Configure → Reproduce a study run**. Run **Study evaluation** on the panel provided in the JSON after training. The `*-verified-*` files preserve the native Python replay results.

### V7 factored SARSA diagnostic

The extended single-table SARSA fits sometimes reached four orders in development but fell short on confirmation. Recharge credit and multi-step updates alone did not yield a passing configuration. Factored action values address the repeated need to learn similar choices at different charge levels and peer positions. In the first development screen, factored SARSA with individual rewards and varied training starts passed all four standard cases on each of four training seeds (7187, 7193, 7207, and 7229).

The first factored fit used one-step SARSA for 10,000 shifts, a learning rate of 0.30, a discount of 0.995, minimum exploration of 0.01, decay fraction of 0.50, and zero initial action values. Each training robot independently drew an initial charge from {22, 27, 32, 37, 42, 47, 50}, and both began confirmation shifts at 50 units. Delivery, pickup, queue arrival, packing, and return credits were 250, 35, 60, 80, and 120. Recharge earned 3 per unit added. Active time cost 1 per tick, energy cost 3 per unit, a denied move cost 12, and depletion cost 150.

| Configuration | Replication passes | Orders staged across eight shifts |
| --- | ---: | ---: |
| Default SARSA | 0/8 | 0 |
| Reward-only SARSA | 0/8 | 6 |
| Tuned single-table SARSA, matched to the factored fit | 0/8 | 18 |
| Factored SARSA | 6/8 | 32 |

Seeds 8231 and 8243 each passed three of four held-out schedules. Both policies staged four orders in every 80-tick shift. The CARTON-first burst failed once due to two stalls and once due to one depletion. The first factored configuration also passed 6/8 on the initial confirmation panel. The matched single-table control used the same rewards, training charge exposure, peer state, and other learner settings. Its result supports the benefit of factoring the action values. Trial-level records and reproductions are in `download.csv/bmds2114-factored-sarsa-20261208-v7-*`.

### V7 passing configuration

The next round retained the factored learner and reward weights, allowed up to 12,000 shifts, and selected a policy checkpoint using development schedules. From episode 6,000 onward, every 250 episodes the learner evaluated its frozen policy on 12 development shifts. These crossed the four workload and first-SKU cases with release offsets of 0, −2, and +2 ticks after tick zero. The rank prioritizes passes, staged orders, fewer depletions, shorter mean cycle time, lower energy use, and fewer traffic denials. Three independent development fits (7253, 7277, and 7291) passed 36/36 with selected checkpoints at 9,000, 9,500, and 8,000 episodes. Two alternative settings also passed 36/36 in development. The selected recipe had the shortest mean cycle time among those settings. These development evaluations selected a policy within each fit and made no updates to its action values.

The recipe was frozen before confirmation. The fits on fresh seeds 8423 and 8443 selected episodes 12,000 and 11,500, respectively, using only the development shifts. The held-out replication panel moved post-zero releases one tick later, and the initial confirmation panel moved them three ticks earlier. Both panels retained the same 80-tick horizon, full starting charge, and four-order target.

| Configuration | Replication passes | Orders staged | Mean order cycle ticks | Mean shift energy |
| --- | ---: | ---: | ---: | ---: |
| Default SARSA | 0/8 | 0 | — | 91.90 |
| Reward-only SARSA | 0/8 | 6 | — | 54.40 |
| Tuned single-table SARSA | 0/8 | 16 | 36.63 | 84.85 |
| Factored SARSA using the final training policy | 8/8 | 32 | 29.75 | 103.55 |
| Factored SARSA using the development checkpoint | **8/8** | **32** | **29.44** | **103.70** |

The selected checkpoints also passed **8/8** on the initial confirmation panel, with a mean cycle time of 31.34 ticks and mean shift energy of 103.20. They staged exactly four orders per shift across both panels, giving five orders per 100 ticks. Both policies had zero depletions, blocked moves, and stalls. Each panel contained one isolated movement denial, which the simulator records separately from a stall. The matched final-policy control tied the replication pass rate and used 0.15 fewer energy units per shift on average. The selected checkpoint was 0.31 ticks faster per order under the stated efficiency ranking.

Deterministic dispatch staged the same four orders in every distinct schedule. It averaged 28.56 cycle ticks on the replication panel and 30.00 on the initial panel. It passed all four replication schedules and three of the four initial schedules. Its CARTON-first paced shift on the initial panel had one depletion. The eight reference trials are recorded in `download.csv/bmds2114-v7-checkpoints-20261208-matched-dispatch.csv`.

Manifests, episode and trial CSVs, and per-seed JSON files are under `download.csv/bmds2114-v7-checkpoints-20261208-*`. The website exposes the same settings under **SARSA action values → Factored state tables** and **Policy used after training → Best development checkpoint**. **Study evaluation** reports the selected episode and can evaluate the shifted development schedules or the reserved panels. The production v31 browser retrained seed 8443 for 12,000 shifts, selected the same episode-11,500 checkpoint, and exactly reproduced all four replication trial records.

The following comparisons document the earlier simulator and learning packages.

| Decision | Baseline and follow-up | Interpretation |
| ----------- | ---------------------- | ---------------------- |
| V2 training protocol | 8/12 at 750 target episodes, 12/12 at 24,000 target ticks with defaults. | Training exposure and exploration scheduling changed together. New seeds reproduced the fixed-case result. |
| V2 reward and discount | 12/12 defaults, 12/12 reduced time cost, 6/12 higher discount at matched exposure. | Keep the defaults. The tested reward change did not improve operational results. |
| V3 protocol transfer | 7/12 at 750 target episodes, 10/12 at the extended tick budget. | The same extension helped; low-charge failures persisted. |
| V4 layout exposure | Original-only DQN 3/12 on offset floor, mixed-floor DQN 8/12 under matched ticks. | Extra floor exposure helped the tested DQN transfer. |
| V5 feature and guide | Full 13/24, ablated 24/24 with the same traffic rules and tick budget. | Quantifies the combined intervention under this traffic system. |
| V6 action execution | Same actors, greedy 12/24 and sampled 23/24. | Directly isolates the change to the execution rule for local PPO. |
| V7 operating policy | PPO 4.53 paced and 4.43 burst, dispatch 5.00 for both. | Dispatch remains the benchmark under the tested shifts. |

![Figure 6. Controlled V4 layout and V7 workload comparisons. Layout bars give completed cases out of 12 per floor and configuration. Workload bars give orders staged per 100 ticks averaged over 24 pairings per workload.](figures/follow-up-comparisons.png){width=5.7in}

![Figure 7. Controlled V5 shared-aisle and V6 two-robot comparisons. The V5 bars show the joint traffic-feature and guide intervention. The V6 bars show sampled and greedy execution from the same PPO policies and the additional greedy fleet DQN comparison.](figures/study-traffic-fleet.png){width=5.7in}

# 7. Results, Evaluation and Discussion

## 7.1 Answer to the research questions

In the scratch-only study, Q-learning achieved 4/4 V0 passes at 180 episodes, tied with SARSA on pass rate, mean ticks, energy, and denials. V1 Q-learning achieved 8/8 at 480 episodes on the alternate starts, averaging 14 ticks and 13.20 energy units. V1 PPO achieved 8/8 in the wider follow-up at 960 episodes, averaging 15 ticks and 14.20 energy units on different seeds. V2 SARSA passed 16/16 varied-charge confirmation trials and 8/8 on the original replication panel. V3 SARSA and PPO each passed all 16 cases in the 4,800-episode operations follow-up. V7 factored SARSA with development checkpoint selection passed all 16 trials across both reserved panels. The pilot comparisons below describe the earlier training protocol.

| Objective | Evidence | Implication |
| --------------- | ------------------- | ---------------------- |
| Fixed-floor competence | Nine hosted V0–V1 frozen trials completed at reference time. The local study repeated all nine successful cases. | Use tabular Q-learning for the fixed-floor baseline and enforce service validity in the simulator. |
| Robustness under added requirements | V2 met its fixed-case references after an extended protocol and new training seeds. Some extended V3 low-charge cases still failed. V4 mixed training improved offset-floor completion and V5 showed a measurable configuration effect. | Check charge and service conditions before comparing learners. Test representation and training diversity when the floor changes. Test traffic changes under matched schedules. |
| Shift-level performance | Sampled PPO improved V6 joint completion relative to greedy replay. In V7, deterministic dispatch produced at least as many staged orders in every matched pairing. | Choose fleet action execution using joint results and retain dispatch as the operational benchmark for the observed recurring workloads. |

The central question is answered in stages. Learning can meet route and service references on the tested fixed floor. A measured change in the environment can justify a different representation or action selection. Layout diversity helped DQN in the V4 comparison, and sampled execution helped the fitted PPO actors in V6. In the V7 shift scenarios, the added capability did not yield a throughput advantage over dispatch. The choice of learner is therefore tied to what each phase adds and to the relevant matched evidence.

## 7.2 Business implications

**Reliable release and pickup.** Correct-item and stage-completion gates provide an auditable definition of work completed. A routing improvement has operating value only when it maintains those gates. Keep route comparisons paired by order or item type so travel changes do not hide item-specific errors.

**Charge readiness.** The low-charge traces illustrate an avoidable source of unfinished work. A departure-readiness check and separate measurement of charging waits would help operations distinguish assigned orders that can finish from ones likely to lose the robot partway through the aisle.

**Layout and traffic changes.** Validate reachable routes, service points, and the movement resolver before evaluating a learned policy on a changed aisle plan. The V5 result motivates checking the added information and training guidance together with conflict outcomes. Its traffic policy assessment is confined to scripted replenishment on the original floor.

**Queue and capacity decisions.** The deterministic reference staged four orders in both tested 80-tick workloads. With twice as many released in the burst panel, its backlog increased from two to eight. Separate work release, service demand, and movement measures in a shift review. A queue with fewer waiting ticks can still leave more orders unfinished if fewer orders reach packing.

## 7.3 Limits of the evidence

The private dashboard labels site behavior and provides traces for the observed version. The additional V4 browser test is from confirmed v15, while the controlled local batches use a different, identified v14 release. Compare conditions within their own series. The V4 comparison changes the learner package, including its representation, exploration, and shaping. The V5 ablation changes two elements together. The V6 mode experiment isolates sampled versus greedy execution for the tested PPO actors. Any package comparison with fleet DQN also depends on training exposure and its configured action policy.

Three repeated seeds help show variation, but each panel shares a small collection of order, floor, charge, traffic, and release cases. Counts describe tested coverage. Facility safety and throughput require independent observations. Charted energy and simulated time require calibration for comparison with physical systems. The model uses discrete ticks and actions and has no changing speed or gyroscope setting.

Current scratch-only tests meet the acceptance rules on the reported V0–V7 panels. In V4, the final PPO recipe completed every mission across two offset floors excluded from training. Its reward search used the same case matrix with earlier fits. The V7 confirmatory panels vary release timing on the same floor. Facility validation requires additional independent floor geometries, release streams, and training seeds.

# 8. Conclusion and Future Work

Q-learning provides a starting point for fixed-floor navigation, correct-order pickup, and charge and service diagnosis. The scratch follow-up confirmed SARSA for V3 packing and staging, factored PPO for V4 transfer, and Q-learning for V5 shared aisles and V6 joint delivery. These recipes passed all reported operational trials after extending training and testing state or reward changes appropriate to each phase. The earlier pilots explain how layout exposure, traffic observations, and sampled execution influenced candidate selection. In V7, dispatch remains the operational reference for throughput and backlog.

The scratch-only study supports Q-learning as a baseline for V0 and V1 on the tested cases. V2 SARSA met every recorded confirmation check after varying the training charge and grouping battery readings. V7 factored SARSA with development checkpoint selection staged four orders in every reserved shift with zero depletions, blocked moves, or stalls. Further work should verify candidate policies on new floors and release patterns. Warehouse RL Lab reproduces the configured training and frozen trials and visualizes the learned and reference behavior. [Dashboard illustration](#dashboard-demonstration).

A possible V8 would adapt V7 to a facility with an approved floor plan and fleet specification. Measured order arrivals and travel, pickup, packing, and charging times would support calibration. Separate facility observations would test whether the model reproduces route times, station waits, and throughput. [Site-based simulation proposal](../research/Warehouse_Environment_Roadmap.md#future-possibility).

# References

- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature, 518*, 529–533. [https://doi.org/10.1038/nature14236](https://doi.org/10.1038/nature14236).
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347. [Original preprint](https://arxiv.org/abs/1707.06347).
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*, 279–292. [https://doi.org/10.1007/BF00992698](https://doi.org/10.1007/BF00992698).
- Wurman, P. R., D’Andrea, R., & Mountz, M. (2008). Coordinating hundreds of cooperative, autonomous vehicles in warehouses. *AI Magazine, 29*(1), 9–19. [https://doi.org/10.1609/aimag.v29i1.2082](https://doi.org/10.1609/aimag.v29i1.2082).
- Warehouse RL Lab (2026). [Simulator and dashboard](https://warehouse-rl-lab.teamngnew-6178.chatgpt.site), private project site. See [Appendix A](#run-provenance) for the study releases and [Appendix C](#appendix-c-case-level-measurements) for the results.

# Appendices {#study-appendices}

## Appendix A. Run settings and provenance {#run-provenance}

### A.1 Source records and live training

A training row describes a completed episode or shift. A frozen evaluation row describes one fresh execution of the fitted policy, paired with a route or dispatch reference as applicable.

| Series | Source and role |
| --- | --- |
| Initial browser study | Private Warehouse RL Lab, 1 and 4 December 2026. Thirteen dashboard CSV exports record target training. Separate browser replay observations record frozen outcomes and reference traces. |
| Additional browser V4 test | Hosted v15, source `6b5e663756215c54425edfd1edd71a164b8506c3`. One Q-learning export and eight frozen cases on two floors. |
| Controlled study | Packaged v14, source `34a6a258e0a9b0614aae2db4f91eb703e8fc8c9d`. Matched scripts recorded run budgets, completed training episodes, frozen cases, and selected traces for V0–V7. |
| Scratch-only study | Local and website runs on 8 December 2026. The final V2 and V7 CSVs and reproduction files record training seeds, configurations, cases, and the simulator fingerprint. Site v31 was deployed at 18:43 SGT from Site source `250fba52a035f675e8e6a9ab272d2f9331b3dec4`, built from the `codex/hint-free-training` worktree at base `3635088` with the verified study changes. Its simulator fingerprint is `f2cd8acf8c785d81ee6f53b7cf9970810cada265618ceb8e72395b6895930513`. |

| Phase and configuration | Training seeds | Target scope | Recorded target ticks |
| ----------- | ------- | ----------- | -----------: |
| V0 Q-learning | 17, 42, 73 | 1,500 episodes per seed | 61,895 / 60,981 / 59,986 |
| V1 Q-learning | 17, 42, 73 | 1,500 episodes per seed | 58,984 / 58,758 / 57,945 |
| V2 Q-learning, warm start | 42 | 750 target episodes plus 750 warm-up | 12,961 |
| V3 Q-learning, warm start | 42 | 750 target episodes plus 750 warm-up | 14,745 |
| V4 DQN, original | 42 | 500 episodes | 26,149 |
| V4 DQN, mixed | 42 | 500 episodes | 20,705 |
| V4 Q-learning, original, v15 | 42 | 500 episodes | 11,723 |
| V5 DQN | 42 | 500 episodes | 20,596 |
| V6 local PPO | 42 | 1,500 episodes | 37,068 |
| V7 local PPO | 42 | 1,500 shifts | 120,000 |

V2 live pretraining used 30,856 ticks on stocked racks before charge limits were applied. V3 live pretraining used 36,229 ticks with packing enabled and without the battery constraint. The initial V4 configurations used a shared episode budget. The different tick totals motivated a controlled, equal-exposure comparison.

### A.2 Packaged learner settings

| Learner or protocol | Settings applied |
| ---------------- | ------------------------------ |
| Single-robot Q-learning | Learning rate 1.00, discount 0.85, initial action value 100, exploration floor 0.02, exploration decay fraction 0.85. |
| Layout and shared-aisle DQN | Discount 0.98, exploration floor 0.05, exploration decay fraction 0.80, network update rate 0.015. |
| Local fleet PPO | Actor rate 0.002, critic rate 0.005, discount 0.98, advantage factor 0.95, clip ratio 0.20, three epochs, rollout of ten episodes. |
| V2 development intervention | At the same V2 target tick budget, compare time cost 0.20 and 0.05 at discount 0.85. Then compare discount 0.85 and 0.95 with the retained time cost. Warm-up uses defaults in all arms. |
| Fixed-tick schedule | Stop each target run at 24,000 ticks. Schedule exploration against consumed target ticks. Preserve the final partial episode's interaction exposure in the run ledger. |
| V6 and V7 | Train 1,500 episodes or shifts per seed. On V6, replay each case once per PPO execution mode. On V7, replay each case at four sample indices and attach its deterministic dispatch result. |

Packaged runs use development seeds 17, 42, and 73. V2 confirmation uses 101, 137, and 181. Record V2–V3 warm-up ticks separately from target ticks. In a fixed-tick run, completed-episode ticks plus partial-episode ticks must equal 24,000. In V6, policies can finish or fail at different ticks, so equal episode counts can produce different interaction budgets.

### A.3 Controlled comparison design {#controlled-runs}

For each row, train with the stated budget, freeze the policy, run each case under the same simulator rules as its comparator, and record the outcome and operational measures. In V2–V5 fixed-tick comparisons, advance the exploration schedule against target interactions. Preserve learning updates and elapsed ticks from the final partial episode in the budget ledger and count training outcomes from completed episodes.

| Phase | Conditions and exposure | Matched frozen evaluation |
| --- | --- | --- |
| [V0](#evidence-v0) | Q-learning, 1,500 episodes per seed. | One original-floor round trip per seed. |
| [V1](#evidence-v1) | Q-learning, 1,500 episodes per seed. | Both items per seed on the original floor. |
| [V2](#evidence-v2) | 750 V1 warm-up episodes per seed. Compare 750 target episodes with the extended 24,000-tick protocol. Within the extended protocol, compare defaults, time cost 0.05, and discount 0.95. Confirm defaults at 24,000 ticks using new seeds. | Two items × two starting charges per seed. Within development, each seed's three intervention arms share its warm-up. |
| [V3](#evidence-v3) | 750 packing warm-up episodes with unrestricted charge. Compare 750 target episodes with 24,000 target ticks using default Q-learning settings. | Two items × two charges per seed. Packing service is required before staging. |
| [V4](#evidence-v4) | Original-only Q-learning, original-only DQN, and DQN with original and parallel training floors. Each uses 24,000 target ticks per seed. | Four item-by-charge cases per floor and seed on the original and offset floors. |
| [V5](#evidence-v5) | Full DQN traffic inputs and guide versus ten inputs zeroed and the base guide. Each uses 24,000 target ticks per seed. | Two items × two charges × two release times per seed. The collision resolver and traffic timing are shared. |
| [V6](#evidence-v6) | PPO and fleet DQN each train for 1,500 episodes per seed. The two PPO replay modes use identical fitted actors. | Two assignments × two charges per robot per seed. One replay in each PPO mode per case. Fleet DQN uses greedy replay. |
| [V7](#evidence-v7) | PPO trains for 1,500 80-tick shifts per seed. | Two workloads × two first items × four PPO samples per seed. Attach the deterministic dispatch result for the same release case. |

## Appendix B. Data dictionary and audit guide {#study-audit}

### B.1 Measurement rules

| Data family | Representative fields | Meaning and checks |
| -------- | --------------- | -------------------- |
| Run identity | `phase`, `environment`, `algorithm`, `condition`, `seed` | Phase or environment identifies rules. Condition identifies the intervention where applicable. |
| Training exposure | `episode`, `steps`, `pretraining_episodes`, `pretraining_ticks`, `partial_ticks` | Sum target steps; add warm-up and partial ticks once. Run-level warm-up metadata can repeat across every exported episode. |
| State and scenario | `order`, `battery_case`, `layout`, `release_tick`, `workload`, `case_id`, `sample` | Use relevant case fields to match frozen replays. Add mode or condition when the same case is repeated. |
| Order milestones | `pickup_tick`, `pack_tick`, `delivery_tick`, `orders_completed` | Tick of the service or reported number of orders staged. An empty milestone indicates an inapplicable or unreached event. |
| Episode result | `outcome`, `steps`, `energy`, `optimal_steps` | Terminal status, elapsed ticks, synthetic energy, and reference ticks where applicable. |
| Charging | `initial_charge`, `end_charge`, `charge_ticks`, `charge_added` | Starting and remaining energy, wait duration, and energy gained at the charger. |
| Traffic and coordination | `primary_denials`, `scripted_denials`, `first_denials`, `second_denials`, `stall_ticks` | Counts of denied requests and stalled ticks. Sum the two robot denial fields for a fleet trial. |
| Shift service | `released`, `throughput`, `backlog`, `unassigned`, `queue_wait_ticks` | Work released, staged orders per 100 ticks, unfinished and unassigned orders, total packing queue wait. |
| Rewards and reference | `reward_*`, `weight_*`, `dispatch_*` | Episode reward account, applied weights where exported, and the matched modeled dispatch results. |

For V2, group frozen rows by stage and condition. Count delivered cases, then count low-charge refill deliveries and delivered rows whose elapsed ticks equal the route reference. For V4, group by condition and floor and confirm equal target exposure against the run budget. For V7, group by workload and average the paired policy and dispatch results across the same rows. Each shift has 80 ticks, so four staged orders correspond to 4 × 100 ÷ 80 = 5.00 orders per 100 ticks.

### B.2 Worked audit of V6 joint completion {#worked-audit}

Count a joint success when both robots stage their orders in a single frozen trial. The denominator for each PPO mode is eight cases × three seeds = 24. The first four rows of the [V6 case table](#evidence-v6) are carton-first. The sampled PPO success counts for these four rows are 2, 3, 3, and 3, totaling 11. The four refill-first rows add 12, giving **23/24**. Greedy PPO earns 0 carton-first and 12 refill-first joint successes, giving **12/24**.

The excerpt below shows one matched case from the controlled v14 replay. The seed, orders, starting charge, and fitted actors are common to both rows. The joint reference finishes in 17 ticks.

| Training seed | AMR 1 item | Starting charge per AMR | PPO mode | End condition | Elapsed ticks | Orders staged |
| ---: | --- | ---: | --- | --- | ---: | ---: |
| 17 | Carton | 19 | Sampled | Delivered | 25 | 2 |
| 17 | Carton | 19 | Greedy | Depleted | 40 | 0 |

## Appendix C. Case-level measurements {#appendix-c-case-level-measurements}

### C.1 V0 navigation {#evidence-v0}

The hosted frozen policy and the packaged replication returned to B6 in 14 ticks for each seed. The route reference reaches I6 at tick 7 and B6 at tick 14. Each hosted and packaged replay used 14 energy units. See the [dashboard replay example](#dashboard-demonstration).

| Seed | Hosted training successes out of 1,500 | Hosted training ticks | Hosted frozen ticks | Packaged frozen ticks |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 1,248 | 61,895 | 14 | 14 |
| 42 | 1,272 | 60,981 | 14 | 14 |
| 73 | 1,257 | 59,986 | 14 | 14 |

### C.2 V1 stocked racks {#evidence-v1}

Both orders had a 14-tick route reference. The hosted and packaged evaluations matched that reference for both items at each seed. Packaged replays used 13.2 energy units per order. The directly scripted workflow checks recorded no pickup at a wrong bay and no successful delivery on an empty arrival at the dock.

| Seed | Hosted training successes out of 1,500 | Hosted frozen ticks, carton / refill | Packaged frozen ticks, carton / refill |
| ---: | ---: | ---: | ---: |
| 17 | 1,260 | 14 / 14 | 14 / 14 |
| 42 | 1,271 | 14 / 14 | 14 / 14 |
| 73 | 1,275 | 14 / 14 | 14 / 14 |

The hosted seed-73 refill trace reached H9 at tick 9, picked at tick 10, and delivered at tick 14 using 13.2 energy units.

### C.3 V2 charging dock {#evidence-v2}

The initial and extended default columns use seeds 17, 42, and 73. Confirmation uses seeds 101, 137, and 181 on the same four cases.

| Case | Reference ticks | 750 target episodes | 24,000 target ticks | New-seed confirmation |
| ---------- | ---: | ---: | ---: | ---: |
| Carton, full | 14 | 3/3 | 3/3 | 3/3 |
| Refill, full | 14 | 3/3 | 3/3 | 3/3 |
| Carton, low | 16 | 2/3 | 3/3 | 3/3 |
| Refill, low | 16 | 0/3 | 3/3 | 3/3 |

The hosted seed-42 low-charge refill skipped charging and depleted at tick 15. The three initial packaged policies depleted at ticks 24, 15, and 22 after zero, zero, and one charging tick, respectively. In each default extended or confirmation run, the policy charged twice on this case and finished at tick 16. Across the 12 matched development cases, lowering the time cost tied the default at 12 completions. Raising the discount produced six completions. [Selected charge traces](#fig-charging-traces).

### C.4 V3 pack and stage {#evidence-v3}

The direct service check placed an unpacked order on the staging cell. The order remained open. The table compares the same three development seeds under the original and extended training protocols. Independent-seed confirmation is planned.

| Case | Reference ticks | 750 target episodes | 24,000 target ticks |
| --- | ---: | ---: | ---: |
| Carton, full | 17 | 3/3 | 3/3 |
| Refill, full | 17 | 3/3 | 3/3 |
| Carton, low | 19 | 1/3 | 2/3 |
| Refill, low | 19 | 0/3 | 2/3 |

The three initial low-charge refill policies depleted at ticks 26, 26, and 22 after zero charging ticks each. After the protocol extension, two seeds charged twice and matched the 19-tick refill reference. Seed 17 depleted at tick 26. [Selected charge traces](#fig-charging-traces).

### C.5 V4 transfer by item and charge {#evidence-v4}

Each count is out of three trained policies. Both original-floor configurations trained on original-only experience. The mixed DQN also trained on parallel aisles. The offset floor was withheld from all training. The two-floor configuration improved completion most clearly on the original floor and for the offset carton. The offset low-charge refill remained the least reliable tested case for the mixed policy.

| Floor and case | Q-learning original | DQN original | DQN mixed |
| ------------ | ---: | ---: | ---: |
| Original carton, full | 0/3 | 1/3 | 3/3 |
| Original carton, low | 0/3 | 1/3 | 3/3 |
| Original refill, full | 0/3 | 1/3 | 3/3 |
| Original refill, low | 0/3 | 1/3 | 3/3 |
| Offset carton, full | 0/3 | 1/3 | 3/3 |
| Offset carton, low | 0/3 | 1/3 | 2/3 |
| Offset refill, full | 0/3 | 1/3 | 2/3 |
| Offset refill, low | 0/3 | 0/3 | 1/3 |

Seed 42 completed all four original-floor trials in mixed training at 45–99 ticks, whereas seeds 17 and 73 matched the 17- or 19-tick reference in all original-floor trials. In the earlier browser series, each DQN completed 2/4 original and 0/4 offset trials. The additional v15 original-only Q-learning run completed 0/4 on each floor. Those browser observations are separate from the equal-tick comparison above.

### C.6 V5 traffic release timing {#evidence-v5}

Each release subgroup contains four item-and-charge cases per policy and three seeds. Under both schedules, the traffic-feature and guide ablation staged every order. Reporting release timing establishes the range of congestion tested.

| Release tick | Full features and guide | Ablated features and base guide | Full-configuration failure count |
| ------ | ---: | ---: | ----------- |
| 7 | 7/12 | 12/12 | Three depletions, two timeouts |
| 10 | 6/12 | 12/12 | Four depletions, two timeouts |

The traffic robot's priority and movement rules stayed in effect in both arms. The two arms recorded five and six primary-robot denials and seven and five stall ticks, respectively. In the selected browser low-charge refill case, the DQN policy and route reference each finished at tick 19, with zero denials or stalls in the learned replay.

### C.7 V6 coordination by assignment and battery {#evidence-v6}

| AMR 1 item | AMR 1 / 2 charge | Joint reference ticks | PPO sampled | PPO greedy | DQN greedy |
| ----- | --------- | ---: | ---: | ---: | ---: |
| Carton | Low / low | 17 | 2/3 | 0/3 | 0/3 |
| Carton | Low / full | 17 | 3/3 | 0/3 | 0/3 |
| Carton | Full / low | 17 | 3/3 | 0/3 | 1/3 |
| Carton | Full / full | 17 | 3/3 | 0/3 | 1/3 |
| Refill | Low / low | 22 | 3/3 | 3/3 | 1/3 |
| Refill | Low / full | 21 | 3/3 | 3/3 | 1/3 |
| Refill | Full / low | 22 | 3/3 | 3/3 | 1/3 |
| Refill | Full / full | 21 | 3/3 | 3/3 | 1/3 |

One frozen trial per case and seed contributes to each column. Full charge is 21 units, and low charge is 19 units. AMR 2 receives the other item. Sampling changed the outcome most strongly in the carton-first cases. All refill-first PPO trials succeeded under both execution modes. The [worked audit in Appendix B.2](#worked-audit) shows how the case counts produce the joint success totals.

### C.8 V7 release schedule and shift outcomes {#evidence-v7}

The paced schedule releases six orders at ticks 0, 0, 28, 40, 58, and 72. The burst schedule releases two orders at each of ticks 0, 8, 16, 24, 32, and 40. Starting with either item, the two item types alternate. Each learned-policy subgroup contains 12 sampled shifts. Its deterministic reference is one scenario reused for those pairings.

| Workload and first item | PPO staged per shift | Dispatch staged | PPO queue ticks | Dispatch queue ticks | PPO pending |
| ------------- | ---: | ---: | ---: | ---: | ---: |
| Paced, carton | 3.75 | 4 | 10.50 | 11 | 1.42 |
| Paced, refill | 3.50 | 4 | 7.17 | 6 | 1.33 |
| Burst, carton | 3.50 | 4 | 9.75 | 11 | 7.58 |
| Burst, refill | 3.58 | 4 | 5.25 | 6 | 7.00 |

Dispatch ended with two unfinished orders in the paced case and eight in the burst case, regardless of the first item. The first-item split shows how the same dispatch throughput can coincide with different queue times. PPO's burst cohorts averaged at least seven unassigned orders by shift end. Counting unassigned work exposes workload pressure at the assignment and robot-availability stage, alongside the measured packing wait.

## Appendix D. Warehouse RL Lab dashboard {#dashboard-demonstration}

![Figure 8. Warehouse RL Lab after a V0 navigation run. The left panel shows frozen-policy replay at tick 14 of 14. The right panel shows training outcomes and episode records for a completed run of 1,500 episodes.](figures/study-dashboard-replay.jpg){width=5.7in}

This V0 Q-learning demonstration was captured on the hosted dashboard on 4 December 2026. The recorded experiment results are in [Appendix C.1](#evidence-v0).

1. **Configure**, at the top, opens the phase, learner, seed, and training-budget controls.
2. **Learning outcomes**, on the right, reports training progress and recent performance. **Download CSV** exports the training records.
3. **Trained policy replay**, on the left, shows the frozen policy's path and the current transition. **Play fastest route** opens the matched route reference for navigation.

The subsequent Factory Studio adds a live view of a newly saved policy. It starts a fresh scenario, applies the frozen policy one simulation tick at a time, and displays the terminal outcome. The homepage's repeating V7 reference is an illustration of the fixed-length workload. These display features do not add trials to the reported experiments.
