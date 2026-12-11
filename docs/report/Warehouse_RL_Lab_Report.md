---
title: Learning to Fulfill Warehouse Orders
subtitle: Training Warehouse Robot Policies from Scratch Across Eight Simulation Phases
date: "8 December 2026"
---

# Abstract / Executive Summary

Warehouse robots must deliver the correct item, keep enough battery charge, pass through packing, and share aisles with other robots. This project asks which reinforcement learning methods can learn reliable movement for such a robot. We built a grid simulator with eight phases, V0 to V7. Each phase adds one operating constraint, from a single delivery in V0 to a two-robot, 80-tick work shift in V7. Every policy trained from scratch, with no route hints and no copied policies. We compared Q-learning, SARSA, Deep Q-Network (DQN), and Proximal Policy Optimization (PPO). Each method had a default fit, a fit with a tuned reward, and a tuned fit. Only V0 cleared a full confirmation panel in the initial screen. Q-learning and SARSA tied for first with 4/4 passes each and equal time and energy. Targeted follow-up experiments then found a passing configuration for every later phase. Q-learning passed 8/8 trials in V1, 32/32 in V5, and 16/16 in V6. SARSA with grouped charge levels passed 16/16 in V2 and 16/16 in V3. PPO with factored action preferences passed 32/32 in V4 on two floor layouts that training did not include. SARSA with factored action values passed 16/16 shifts in V7 and staged four orders in every shift. A rule-based dispatcher matched that output with shorter order cycle times. The final selections reflect the configurations, search budgets, and test panels used in each phase.

# 1. Introduction and Problem Statement

## 1.1 Context and stakeholders

Many warehouses use autonomous mobile robots (AMRs) to move items between storage, packing, and shipping areas. Warehouse operators need these robots to complete orders without errors, delays, or battery failures. A robot can take a short path and still fail an order. It can collect the wrong item, skip the packing station, or run out of charge. When two robots share aisles and stations, two sensible moves can conflict. During a work shift, new orders keep arriving after the first delivery. The robots must therefore sustain capacity, not only finish one task.

## 1.2 Problem statement

This project treats robot movement as a reinforcement learning (RL) task. In RL, an agent learns a policy from reward signals. The policy maps what the robot observes to an action. In this project, the action is a move of one grid cell or a wait. The simulator applies the warehouse rules for dispatch, stock, services, and traffic. The problem is to find policies that complete the service sequence reliably and efficiently as the warehouse adds constraints.

Fixed route plans and rule-based dispatchers work well when the layout and the rules are known in advance. They need manual changes when charge limits, layouts, or traffic patterns change. A learned policy can adapt from experience instead. However, warehouse rewards are sparse, because the main reward arrives only when an order is complete. Sparse rewards make learned policies hard to train. This project measures how far scratch-trained policies get under these conditions.

## 1.3 Research question and objectives

**Research question.** Which policy configurations, trained from scratch, learned reliable and efficient movement as the simulated warehouse progressed from one-way delivery to recurring two-robot fulfillment? What evidence justified the selection of each configuration?

The project had three measurable objectives:

1. In V0 and V1, learn fixed-floor routing and item-aware pickup. Measure delivery time and energy.
2. In V2 to V6, measure how charging, packing, new layouts, scripted traffic, and a second learning robot affect valid completion. Use paired reward and training comparisons to explain each improvement.
3. In V7, compare recurring fulfillment with a deterministic dispatcher under the same order releases. Measure staged orders, order cycle time, incidents, and unfinished work.

## 1.4 Scope

The experiments use synthetic orders for two stock-keeping units (SKUs). Movement happens on a grid in discrete time steps called ticks. Services such as picking, packing, and charging follow modeled rules. Up to two AMRs learn at the same time. The simulator, not the learner, assigns orders and resolves collisions. The learners choose only movement and waiting. The simulator checks the conditions for each service. All results therefore describe the modeled operations, not a real facility.

The experimental evidence comes from the study completed on 8 December 2026. Earlier pilot studies used route hints or started from earlier policies. They contribute no trials to the result tables.

## 1.5 Expected outputs and success criteria

The project produces four outputs:

- a warehouse simulator with eight phases;
- trained policies, with their training histories and evaluation trials;
- a dashboard that trains policies and replays their trials;
- this report.

A configuration succeeds in a phase when it passes every confirmation trial in that phase. Section 5.2 defines a pass. In short, the robot must complete the mission with no battery depletion, no blocked move, and no stall. In V7, the robots must also stage at least four orders in the 80-tick shift.

## 1.6 Terms used in this report

| Term | Meaning in this report |
| --- | --- |
| Phase | One of the eight simulator versions, V0 to V7. Each phase adds a constraint to the one before it. |
| Tick | One simulation time step. One move or one wait takes one tick. |
| Episode / shift | One complete training or evaluation run. V0–V6 runs are missions of up to 100 ticks. V7 runs are 80-tick shifts. |
| Fit | One training run of one configuration with one training seed. Each fit starts from scratch. |
| Case | One fixed evaluation condition, for example one start cell, item, and starting charge. |
| Trial | One evaluation of one frozen policy on one case. Learning is off during a trial. |
| Test panel | A named, fixed set of cases, such as `initial` or `replication`. |
| Development / confirmation | Development cases help choose a configuration. Confirmation trials use fresh training seeds and decide the reported result. |
| Pass | A trial that completes the mission with no depletion, no blocked move, and no stall (Section 5.2). |
| Initial screen | The first matched comparison of all methods in every phase, at 180 episodes per default fit. |
| Default / reward tuning only / tuned configuration | The three stages of the initial screen: packaged settings, a changed reward with packaged settings, and tuned settings with that reward. |
| Follow-up | A later, phase-specific experiment that targeted the failures seen in the initial screen. |
| Charge band | A group of nearby charge levels that the policy treats as one observation, for example 4 units wide. |
| Factored representation | Action values or preferences are the sum of separate components, such as those for position or charge. Related situations can share the same components during learning. |
| Checkpoint selection | Choosing a saved policy from partway through training by its score on development cases. |
| Simulator fingerprint | A hash of the simulator code. Equal hashes mean the same simulator rules. |

# 2. Background and Related Work

## 2.1 Warehouse routing and control

Wurman, D’Andrea, and Mountz (2008) describe warehouse fulfillment as coordinated work between vehicles, task assignment, and stations. Our simulator copies that workflow structure at a small scale. We use two kinds of rule-based reference. First, a valid model-based route checks that each mission phase is feasible. In V6, a joint reference route covers the interaction of the two robots. Second, in V7, a deterministic dispatcher receives the same order releases as the learned policy. It uses the same conflict resolver and packing rules. Its results give an operating benchmark for recurring work.

## 2.2 Four candidate methods

| Method | How it learns | Use in this project |
| --- | --- | --- |
| Q-learning | Off-policy temporal-difference (TD) control. The update target uses the largest value among the legal next actions. | A tabular reference for fixed, discrete observations. Each new combination of state values usually needs its own experience. |
| SARSA | On-policy TD control. The update target uses the next action that the training policy actually chose. | A direct comparison with Q-learning, with a similar table and exploration design. In V7, we also tested a representation that shares action-value components across related observations. |
| DQN | A neural network estimates one value for each action. A replay buffer and a target network stabilize the updates. | Shares parameters across warehouse feature vectors. The project's small network and training schedule define the version tested. |
| PPO | Collects trajectories, estimates advantages with generalized advantage estimation (GAE), and clips each policy change. | The single-robot experiments used tabular or factored action preferences. Fleet PPO used one actor and one critic per robot, with a shared team reward in the initial screen. |

Q-learning and SARSA follow the TD targets in Watkins and Dayan (1992) and Sutton and Barto (2018). Our DQN adapts the prediction, replay, and target-network ideas of Mnih et al. (2015). The clipped objective for PPO comes from Schulman et al. (2017).

## 2.3 Comparison with this project and the research gap

| Source | Approach | Setting and data | Main measure | Limitation for this project |
| --- | --- | --- | --- | --- |
| Wurman et al. (2008) | Coordinated warehouse vehicles with central task assignment | Deployed fulfillment centers | System design and operation | Describes a full system. It does not compare learning methods. |
| Watkins and Dayan (1992) | Tabular Q-learning | Small discrete tasks | Convergence of action values | Each state needs its own table entry, so large state spaces learn slowly. |
| Sutton and Barto (2018) | SARSA and other TD methods | Textbook tasks | Return and learning speed | Shows the methods, not warehouse constraints. |
| Mnih et al. (2015) | DQN | Atari games, image input | Game score | Needs many interactions. Our small network may not match its scale. |
| Schulman et al. (2017) | PPO | Simulated control tasks and Atari games | Return | Has several hyperparameters that interact with the reward. |

These sources test methods on games and control benchmarks, or they describe a deployed system. They do not show which method suits a small warehouse task as charging, packing, layout changes, traffic, and a second robot are added. This project addresses that practical gap for its own simulator. It holds the simulator, the cases, and the pass criterion fixed within each phase, and it compares the methods under those conditions.

# 3. Dataset / Environment and Exploratory Analysis

## 3.1 Simulated warehouse

The project uses a simulator instead of a fixed dataset. All data comes from seeded simulation runs, so the team owns the data and no access rights apply.

The original floor is a 10 × 10 grid. Rows and columns name the cells. Home is at B6, the carton bay at C3, the refill bay at H9, packing at H6, and the dock or staging area at I6. Each move uses one synthetic energy unit. Where the energy model applies, a wait or a denied move uses 0.2 units. V2–V7 robots have 50-unit batteries. The standard start is a full charge. V2–V6 also offer a low-charge start of 12 units. Each wait at an eligible charger adds one unit of charge, up to the battery capacity. V0–V6 missions end after at most 100 ticks. V7 shifts always run for 80 ticks.

![Figure 1. Original warehouse floor in V0–V3. The V0 arrow shows the seven-move reference from home to the dock. V1 activates the two item bays, V2 makes home a charger, and V3 adds packing immediately west of outbound staging.](figures/study-map-fixed-floor.png)

| Phase | Task and change from the phase before | Reference or stress cases |
| --- | --- | --- |
| V0 | One robot starts loaded and delivers at the dock. Arrival ends the mission. | The standard start at B6 has a seven-tick route. The two confirmation starts have six- and eight-tick routes. |
| V1 | The robot starts empty. It visits the assigned carton or refill bay, waits to pick, and then delivers. | Both item assignments, from two alternate confirmation starts. |
| V2 | The robot can wait at home to charge. The available charge limits movement and service. | Both items at two low and two high reserved charge levels in the focused study. |
| V3 | The robot must pack the picked item before it can stage it. | Both items crossed with reserved charge levels. The workflow checks use the recorded service order. |
| V4 | The same workflow runs with changed aisles and station positions. | The original and a parallel-aisle layout support development. Generated training floors add variety. Training in the final fit excludes two exact offset layouts. |
| V5 | A scripted replenishment robot crosses part of the work route. A resolver handles conflicting move requests. | The script's start tick varies, while its route, speed, and priority rules stay the same. |
| V6 | Two learning robots start with different item assignments and separate chargers. They share aisles, packing, and staging. | Both item orientations and mixed-charge orientations. The mission ends only when both orders stage or the time runs out. |
| V7 | A dispatcher assigns released orders to free robots and reserves stock. Packing serves robots first-in, first-out (FIFO), with two queue bays and three ticks of service. After staging, a robot returns to its charger before it can take another order. | Six paced or twelve burst releases with alternating items. The first item and the release timing after tick zero vary by case. |

![Figure 2. V4 development and transfer floors. The original and parallel-aisle floors were used in development. The two offset floors were excluded from training in the final transfer round. Both move packing and staging to row 9, while the charger and item bays move between the two floors.](figures/study-map-transfer-floors.png)

![Figure 3. Shared-aisle setups in V5–V7. In V5 the scripted robot starts at E5 and crosses the main aisle at E6 and F6. V6 has separate chargers at B6 and E5 with shared packing and staging. V7 adds queue bays at G6 and H5, each adjacent to packing at H6.](figures/study-map-traffic-and-fleet.png)

## 3.2 States, actions, and rewards

**Actions.** Every robot has five actions: Up, Right, Down, Left, and Wait. An action mask removes moves into walls and moves that the robot cannot make. A Wait in the right cell and at the right workflow step picks the assigned item, packs it, or charges the battery.

**Observations.** Each phase adds the information that its new constraint needs:

- V0 observes position and delivery state.
- V1 adds the item assignment and cargo progress.
- V2 adds charge.
- V3 adds packing progress.
- V4 uses the floor geometry and the positions of stations relative to the robot.
- V5 adds information about the scripted traffic.
- V6 and V7 give each learner its own position, the other robot's context, its active target or order progress, its charge, and its legal actions.

A compact tabular state can leave out a distant robot. Each method encodes these inputs in its own way, as table keys or as feature vectors. The same physical task can therefore produce different representations for different methods.

**Reward.** On each tick, let $D$, $P$, and $K$ count valid delivery, pickup, and packing events. Let $C$ be the charge restored and $U$ the charge added above the earlier peak in the episode. Let $E$ be the energy spent. Let $A$, $B$, and $F$ be the charged time, the blocked or denied moves, and the failure events that the phase uses. The reward for one tick is

$$
r_t = w_D D + w_P P + w_K K + w_C C + w_U U - c_T A - c_E E - c_B B - c_F F .
$$

V0–V5 charge the time cost on every tick. They apply the failure penalty on timeout or battery depletion. V6 adds up the events of both robots under the default team reward and applies the fleet failure penalty at the end. V7 adds a queue-entry credit $w_Q Q$ and a return-to-charger credit $w_R R$. V7 charges time for each active robot and uses denial and depletion counts for the matching penalties. Each V7 shift ends at tick 80. The training return is the sum of the tick rewards. A larger coefficient can raise the return without raising the number of staged orders. Return is therefore a weak measure of operational success.

The initial screen started with the default coefficients below. Section 6.2 lists the reward profiles that the later follow-ups used.

| Phase | Delivery / pickup / packing | Restored charge / new peak | Time / energy / blocked or denied / failure | Queue entry / return to charger |
| --- | ---: | ---: | ---: | ---: |
| V0–V5 | 100 / 0 / 0 | 0 / 0 | 0.20 / 0.05 / 1 / 100 | — |
| V6 | 50 / 0 / 0 | 0 / 0 | 0.20 / 0.05 / 1 / 100 | — |
| V7 | 50 / 0 / 0 | 0 / 0 | 0.20 / 0.05 / 0 / 50 | 0 / 0 |

## 3.3 Data generation and records

Every measurement comes from seeded simulation. The records have three levels:

- A **training row** describes one episode or shift. It holds the event outcomes and the reward account.
- An **evaluation row** describes one trial. It uses a separate evaluation seed and records the case.
- A **summary** pools the evaluation rows for one stage and one configuration.

Manifest files record the simulator fingerprints, fit IDs, seeds, and test panels. Failed and timed-out trials stay in every denominator. When a robot never reaches pickup or packing, the record marks that service as not reached.

## 3.4 Training, development, and confirmation split

The study separates three kinds of seeds. **Training seeds** start each fit. **Development cases** help choose rewards, settings, and checkpoints. **Confirmation trials** retrain the chosen configuration on fresh training seeds and evaluate it on a named test panel. Only confirmation trials appear in the reported pass counts.

In the initial screen, the development seeds were 6101 and 6113, and the confirmation seeds were 7103 and 7109. The V1 retry used development seeds 6201 and 6213 and confirmation seeds 7203 and 7209. Each follow-up used its own seeds, listed in Appendix A. The evaluation seed for each case is $8201 + \text{case index} + 101 \times \text{training seed}$.

Two risks of data leakage remain. First, V4's offset layouts were excluded from training, but earlier reward and policy searches used the same case matrix. Second, V2 and V7 each apply two test panels to the same two fitted policies. Section 7.4 discusses both risks.

## 3.5 Exploratory findings

Sparse success made training return a weak guide to operational readiness. A diagnostic policy that chose legal actions uniformly at random ran with seeds 0–255. It reached pickup in 52 of 256 V6 trials and 52 of 256 V7 trials. It staged no orders in V6 and one order in a single V7 shift. The 180-episode initial screen showed the same broad pattern for the four shortlisted methods. After V1, most default fits rarely reached the final delivery reward. Event-level failure patterns guided the refinements in Section 6. We evaluated every selected policy separately with learning turned off.

# 4. Methodology and System Design

## 4.1 End-to-end workflow

Every experiment follows the same pipeline:

1. **Configure.** Choose the phase, method, reward coefficients, learner settings, training budget, and training seed.
2. **Train from scratch.** Run the stated number of episodes or shifts. Record each episode.
3. **Select a checkpoint (some follow-ups only).** Evaluate saved policies on development cases and keep the best one.
4. **Freeze.** Turn learning off and record the policy hash.
5. **Evaluate.** Run the frozen policy on every case of the named test panel.
6. **Rank.** Compare configurations with the ranking rule in Section 5.2.
7. **Archive.** Store the manifests, fit records, and trial rows for audit and reproduction.

Inside each trial, the simulator advances the order, stock, service, and movement state after each tick. The controller receives an observation and chooses one legal move or Wait. In V6 and V7, both robots request actions before the simulator resolves them. A contest for the same cell, a conflicting move, and a repeated stall can affect the outcome in different ways. In V7, the dispatcher keeps releasing and assigning work during the shift. Two policies can therefore face the same release schedule and still receive different assignments, because their robots become free at different times.

## 4.2 Experiment stages

The initial screen used five stages:

1. Fit each shortlisted method from scratch with the default reward and packaged settings. Compare frozen policies on development cases, and choose a provisional leader.
2. Test other rewards on that leader, with its settings and budget held fixed. Keep the default reward when it ranks first or ties under the ranking rule.
3. Apply the chosen reward to all four methods at their default settings. This is the **reward tuning only** stage.
4. Hold the chosen reward fixed and search the stated learner options. Some candidates changed the episode budget, the starting charge in training, or the observation encoding. This is the **tuned configuration** stage.
5. Retrain the chosen configuration of each stage on fresh seeds and evaluate it on matched confirmation cases. When two stages chose the same configuration, reuse the same fit. When the best configuration still failed the pass criterion, run a phase-specific follow-up.

## 4.3 Controls and comparability

Within each phase of the initial screen, we held fixed the simulator rules, the actions, the task inputs, the paired seeds, and the evaluation cases. Each default fit trained for 180 episodes or shifts. Reward-only fits kept the default settings and budget. The tuned stage included two candidates on purpose: single-robot PPO at two and three times the budget, and a low-charge training option in the battery phases. Runs that end early use fewer ticks for the same number of episodes. The records therefore store the actual training ticks separately.

The 480-episode V1 retry changed the training seeds and the cases as well as the budget. It also tested other rewards. Each later follow-up names its matched controls and its larger training budget. Direct comparisons between the default, reward-only, and tuned stages hold only within one documented test panel. No fit continued training from the policy of an earlier phase.

## 4.4 Training without route hints

Every fit starts with a fresh table or fresh model weights. It uses only legal actions and the supplied observations. We excluded route demonstrations, copied policies, exploration biased toward a route, action priors taken from a route, and rewards for progress along a route. The environment still supplies station positions, charge, and credited service events. Rule-based reference routes produce separate diagnostic comparisons. Their actions never enter training. The rest of this report calls this approach "training from scratch".

## 4.5 Software, hardware, and reproducibility

All fits ran in native CPython 3.13.9. The dashboard runs the same Python engine in the browser through Pyodide 314.0.8. Section 6.3 and Appendix A report the runtime checks between the two. The records do not list hardware details beyond the Python runtime. Every fit and trial records its training seed, evaluation seed, configuration, and simulator fingerprint. Appendix A lists the source revisions and evidence files. The evidence script rebuilds the initial-screen counts from the archived trial rows. [Evidence script on GitHub](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/regenerate.py)

## 4.6 Dashboard for visual interpretation

The Warehouse RL Lab dashboard lets a researcher import a run configuration, train from scratch, export episode histories, and run a frozen policy on a named test panel. The floor replay shows the service order, charge, movement, and conflict events. The training curve helps locate sparse progress and unstable learning. A replay illustrates one case only. The formal comparisons come from the complete, paired trial exports.

![Figure 4. The Train interface after a local V0 Q-learning example. The replay shows the robot reaching the dock at tick 7. The learning curve shows individual episode returns and the 25-episode rolling average from the 180 training episodes.](figures/study-navigation-dashboard.jpg)

# 5. Part A — Identifying and Selecting Promising Models

## 5.1 Candidate models and justification

The initial study chose four methods to cover different learning approaches within the tuning budget. Q-learning and SARSA use the same kind of action-value table with different update targets, giving the study an off-policy and an on-policy tabular baseline. DQN tests whether a neural action-value model can share experience across related warehouse observations. PPO adds a policy-optimization comparison by learning action probabilities directly with a clipped update objective. Additional policy-gradient methods would each need their own training and tuning runs across eight phases. The study used PPO to cover policy optimization and kept the shortlist small enough to run the planned comparisons.

The table gives the packaged settings for the initial screen.

| Learner | Packaged settings for the initial screen |
| --- | --- |
| Q-learning | Single robot: learning rate 1.00, discount 0.85, exploration floor 0.02, decay fraction 0.85, initial value 100. Fleet: learning rate 0.25, discount 0.98, initial value 0, and the same exploration schedule. |
| SARSA | Learning rate 0.25, discount 0.98, exploration floor 0.05, decay fraction 0.80, initial value 0. One-step updates. |
| DQN | Discount 0.98, exploration floor 0.05, decay fraction 0.80. Two hidden layers of 16 units and five outputs, a 5,000-transition buffer, rewards scaled by 100, and a target-network refresh every 250 interactions. |
| PPO | Single robot: actor rate 0.25, critic rate 0.20, discount 0.98, GAE factor 0.95, clip ratio 0.20, four epochs. Fleet: actor rate 0.002, critic rate 0.005, three epochs, ten episodes per update, and the same discount, GAE factor, and clip ratio. |

## 5.2 Experimental setup and metrics

**Setup.** The baseline used 180 episodes or shifts per fit for all four methods. Within each phase, all four used the same reward. The initial screen chose a provisional leader from development trials. The reward search then tested other coefficients with that leader's settings held fixed.

**Pass criterion.** A V0–V6 trial passes when the mission completes with zero battery depletions, zero blocked moves, and zero stall ticks. In V6, both robots must stage their orders in the same trial. A V7 trial passes when the robots stage at least four orders within 80 ticks under the same zero-incident conditions. A configuration meets its test panel only when every trial passes.

**Ranking rule.** We rank configurations by these measures, in this order:

1. mean pass rate;
2. mean completed orders;
3. fewer depletions;
4. lower ranking time;
5. lower modeled energy;
6. fewer movement denials.

A failed mission has a ranking time of 101 ticks. A completed mission uses its elapsed ticks. In V7, the ranking time is the mean cycle time of the orders staged in the shift. A shift with no staged orders counts as 80 ticks. Under this rule, a short cycle time cannot outweigh lower throughput. When a tie remains, we report it, even if one configuration went forward as the representative.

**Why these metrics.** The pass rate matches the operational requirement: an order must be correct and incident-free. Time and energy measure efficiency only among configurations that are equally reliable. A movement denial is a resolved conflict, not a failure, so it serves as a tie-break and a diagnostic. The training seed is the unit of independent fits. Several trials on one fitted policy widen case coverage but do not add independent fits.

## 5.3 Baseline results and comparison

The table shows the confirmation results of the default stage. Each score counts passes out of all confirmation trials for that method and phase, including timed-out trials. Appendix A identifies the archived trial records.

| Phase | Required outcome for one pass | Q-learning | SARSA | DQN | PPO | Best baseline result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| V0 | Reach the dock with the preloaded item. | 4/4 | 4/4 | 2/4 | 4/4 | Q-learning and SARSA tied at 7 ticks and 7 energy units. |
| V1 | Pick the assigned item and deliver it to the dock. | 4/8 | 2/8 | 0/8 | 4/8 | Q-learning tied PPO on passes and used less time and energy. |
| V2 | Pick and deliver the assigned item within the battery limits. | 0/8 | 0/8 | 0/8 | 0/8 | DQN led on fewer depletions. |
| V3 | Pick, pack, and stage the assigned item in order. | 0/8 | 0/8 | 0/8 | 0/8 | DQN led on fewer depletions. |
| V4 | Pick, pack, and stage the assigned item on the trial layout. | 0/8 | 0/8 | 0/8 | 0/8 | DQN led with zero depletions. |
| V5 | Pick, pack, and stage the assigned item while sharing aisles with scripted traffic. | 0/8 | 0/8 | 0/8 | 0/8 | DQN led on fewer depletions. |
| V6 | Stage the orders of both robots in the same mission. | 0/8 | 0/8 | 0/8 | 0/8 | DQN led on fewer depletions. |
| V7 | Stage at least four orders during the 80-tick shift. | 0/8 | 0/8 | 0/8 | 0/8 | PPO led with zero depletions. |

Three methods passed all four V0 trials. V1 showed a gap between seeds and start positions, even for the leader. From V2 onward, no method passed a baseline trial.

![Figure 5. Initial-screen confirmation across the four methods in the table. For each phase, the bars show the share of confirmation trials passed under the default and tuned configurations. V0 stayed at 14 of 16 and V1 stayed at 10 of 32. V5 rose from 0 to 1 of 32. All other phases had zero passes in both stages.](figures/study-four-method-screen.png)

## 5.4 Error, pattern, and feature analysis

The failures fell into distinct patterns. Each pattern pointed to a different cause:

- **Waiting without working.** In V2–V6, a low depletion count could mean that the robot waited or circled without completing the task. For example, the tuned DQN fit at seed 9413 in V3 timed out at 100 ticks. It recharged at home again and again and never reached pickup.
- **Leaving with too little charge.** In V4, some robots depleted their battery after pickup. This failure comes from a different decision: leaving the charger with too little charge for the rest of the route.
- **Traffic timing.** In V5, the same script can grant or deny a move request depending on its release time. Grouping trial rows by charge and release timing made these congestion failures easier to locate.
- **Stalls without progress.** In one V7 retry, tuned PPO averaged 15 stalls per shift, against 2.5 for default PPO. Both staged zero orders.

These patterns showed that the final outcome alone does not explain a failure. We therefore recorded intermediate services, charge levels, and movement outcomes next to the completion measures.

## 5.5 Shortlisting

We used four criteria to shortlist configurations for refinement:

1. **Reliability.** A configuration must pass every confirmation trial before final selection.
2. **Progress toward the pass criterion.** Partial passes and fewer depletions show which methods came closest.
3. **Efficiency.** Among equally reliable configurations, lower time and energy win.
4. **Room for a targeted fix.** The failure pattern must suggest a specific change to the reward, representation, or training conditions.

On development cases, PPO recorded a pass in V2 and V3. DQN led V4–V6 on secondary measures, and PPO led V7, all with zero passes. Because only V0 cleared a full confirmation panel, the follow-ups addressed the failure patterns in the remaining phases. Candidate coverage varied with the question each follow-up tested. Section 6.2 gives the evidence for those choices, and Section 7.1 summarizes the final selections.

# 6. Part B — Refining the Model / System

## 6.1 Optimization strategy

Refinement had two parts. The initial screen searched the reward and learner settings, with some tuned candidates changing the training budget. The follow-ups then changed the representation and the training conditions to address specific failures.

**Reward search.** The **reward tuning only** stage evaluates the chosen reward with the default learner settings and training setup. It can keep the default reward. The **tuned configuration** stage holds that reward fixed and changes the learner settings, the training budget, the starting charge in training, the observation encoding, or the checkpoint selection, depending on the phase.

The reward alternatives followed a clear logic:

- The 180-episode screen raised the time cost or the energy cost by 50%, one at a time. This tested whether more costly delay or travel would push a learner toward an efficient mission without changing the service rules.
- The 480-episode retry tested doubled delivery credit and halved failure cost as two separate alternatives.
- The next two service screens used 180 and 320 episodes as their baseline budgets. They tested pickup and packing credits of 5, 20, and 60. The wider screen also tested pickup and packing credits separately. These credits ranged from small incentives to amounts close to the completion credit in the fleet phases.

A low depletion or stall count with zero completed orders could decide an exploratory ranking. The pass criterion therefore stayed the condition for final selection.

**Learner settings.** The search ranges were as follows:

- Tabular methods compared learning rates of 0.12 and 0.45, with exploration floors of 0.10 and 0.05.
- DQN tested exploration floor and decay fraction pairs of 0.10/0.60 and 0.20/0.90.
- Single-robot PPO tested two and three times the episode budget.
- Fleet PPO tested actor rates of 0.004 and 0.008, with rollouts of five and ten episodes.
- Low-charge training candidates tested whether practice with recharging helped the robot decide when to leave.

**Follow-up options.** Later screens added larger service credits, a longer discount horizon, zero tabular initialization, compact charge encodings, factored values, checkpoint selection, and more training. Section 6.2 explains what prompted each one.

We used a targeted manual search instead of a full grid search. Each training run is expensive, and the space of rewards, representations, and settings is too large to search fully. The pass criterion and the matched default controls guard against reading noise as improvement. Section 6.4 gives the full before-and-after results. In the initial screen, only V0 met the pass criterion.

## 6.2 Advanced and combined approaches

The follow-ups start with V1, because V0 already passed in the initial screen. Each follow-up used its own training budget, seeds, and test panel. The table at the end of this section gives the reward coefficients. Appendix A identifies the archived run configurations. [Follow-up data on GitHub](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/derived/follow-up.csv)

Three advanced approaches recur across the phases:

- **Charge bands** group nearby charge levels into one observation. A tabular policy then learns from far fewer distinct charge states.
- **Factored representations** compute action preferences in PPO and action values in SARSA by adding separate components. Experience in one situation updates components that related situations also use.
- **Checkpoint selection** keeps the saved policy that scored best on development cases, instead of the policy at the end of training.

### V1 — Item-aware pickup and delivery

At 180 episodes, Q-learning passed only 4/8 alternate-start trials. A larger retry reopened the comparison on new seeds and alternate starts. Doubled delivery credit and halved failure cost did not beat the default reward. With 480 episodes and the default reward and settings, Q-learning passed all eight cases. It averaged 14.00 ticks and 13.20 energy units. SARSA gained one pass after we raised its learning rate to 0.45. A 960-episode PPO retry stayed at two passes.

A separate service-screen round found another working configuration. On different seeds and cases, PPO passed 8/8 with 960 episodes and zero service credits, at 15.00 ticks and 14.20 energy units. We selected Q-learning because it passed the matched 480-episode retry with the default reward and settings.

| V1 matched retry, fresh seeds 7203 and 7209 | Default | Reward tuning only | Tuned configuration |
| --- | ---: | ---: | ---: |
| Q-learning | 8/8 | 8/8 | 8/8 |
| SARSA | 4/8 | 4/8 | 5/8 |
| DQN | 0/8 | 0/8 | 0/8 |
| PPO | 2/8 | 2/8 | 2/8 |

### V2 — Charging before departure

The initial screen and early PPO charge tests showed a pattern. A larger reward and longer training produced some passes at high charge. Low-charge refill cases still failed. We therefore varied the starting charge in training and tested how finely the policy should observe charge. An intermediate round with mixed starts passed 8/8 on development and 5/8 on shifted charges. The next round focused on Q-learning and SARSA to test how grouping charge levels affected tabular learning. It crossed eight band widths with four learner settings. Development used seeds 6907 and 6911 and charges of 13, 18, 43, and 48 units.

The selected SARSA configuration used:

- 2,900 episodes with varied starting charge;
- charge bands 4 units wide;
- learning rate 0.25, discount 0.99, exploration floor 0.05, decay fraction 0.80;
- zero initial action values;
- the V2 reward in the follow-up reward table.

On fresh seeds 7901 and 7907, it passed both items at charges 11, 17, 41, and 49. The result was 16/16 at a mean of 20.38 ticks and 17.48 energy units. A dashboard-style reproduction matched the 16/16 result. It also passed 8/8 on a second test panel at 14 and 47 units, with the same two training seeds.

The charge bands were the decisive change. With the same budget and varied starts, exact charge passed 1/16 and charge bands passed 16/16. The control with full starts and exact charge also passed only 1/16. This is direct evidence that grouping charge helped, within the chosen representation and settings. The follow-up tested only the two tabular methods. It did not repeat the final charge-band search for every method.

| V2 on the 16-trial charge panel | Default | Reward tuning only | Tuned with exact charge | Tuned with charge bands |
| --- | ---: | ---: | ---: | ---: |
| SARSA | 0/16 | 0/16 | 1/16 full starts and 1/16 varied starts | 16/16 varied starts |

### V3 — Pick, pack, and stage

The first 2,400-episode Q-learning confirmation passed 7/8. Its one failure was a battery depletion in a low-charge refill case. The next round returned to all four methods to test whether the service credits and varied starting charge helped across learner types. Each fit trained for 4,800 episodes, with development seeds 9263 and 9277 and five development charges. The round raised the delivery credit to 200, added pickup and packing credits of 30 and 60, and lowered the failure coefficient to 75. These service credits reward progress through the sequence. Fresh seeds 9413 and 9421 faced both items at charges 11, 17, 41, and 49. Varied training excluded these exact evaluation charges.

| V3, 4,800 episodes, 16 fresh trials per row | Default | Reward tuning only | Tuned configuration | Tuned mean ranking ticks / energy |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0/16 | 2/16 | 13/16 | 39.31 / 24.20 |
| SARSA | 0/16 | 3/16 | **16/16** | **23.38 / 18.38** |
| DQN | 0/16 | 0/16 | 0/16 | 101.00 / 21.65 |
| PPO | 0/16 | **7/16** | **16/16** | 26.13 / 21.13 |

Three methods share one simulator fingerprint. Among them, SARSA ranked first at default settings on fewer depletions, with zero passes. The DQN default came from a separate export. It had a lower mean depletion count of 0.25 and also zero passes. It used the same budget, seeds, and cases under a different simulator fingerprint. Appendix A records that difference. PPO led the reward-only stage.

Tuned SARSA and tuned PPO each passed 8/8 per seed. SARSA won on the time and energy tie-breaks. It used charge bands 4 units wide, varied starts, learning rate 0.20, discount 0.995, exploration floor 0.025, decay fraction 0.65, and zero initial action values. Q-learning used the same settings. PPO kept its packaged settings, with varied starts and charge bands 6 units wide. DQN used varied starts, exploration floor 0.02, and decay fraction 0.90. The tuned DQN fits had no depletions but still timed out and staged no orders. The gain after the reward-only stage combines the new encoding and the varied starts. The tabular fits also changed their learner settings.

### V4 — Transfer across layouts

The first generated-floor screen selected compact PPO on parallel-aisle development. On the first offset cross-aisle test panel, tuned PPO passed 14/16, SARSA 7/16, and Q-learning 2/16. Every default and reward-only configuration of these methods passed 0/16. PPO's two failures were low-charge refill cases. The robot reached pickup and then depleted its battery before packing. A separate PPO fit with factored action preferences also passed 14/16 on new seeds and charges. Training for 24,000 episodes with 75% low-charge starts gave 10/16 on different seeds. Inspection found two problems: early departures with too little charge, and repeated waits at the charger. More training alone did not fix these failures.

The next offset-floor follow-up passed 24/32. Seed 9547 failed all eight of its low-charge cases. We then searched a charging credit that rewards charge added above the earlier peak. This credit encourages useful top-ups. Recharging back up to the earlier peak earns nothing. Two development configurations passed 32/32. Their mean completion times were 23.25 and 24.00 ticks, so the faster one went forward.

The selected PPO policy observed movement relative to the active service target. It computed each action preference by adding components for navigation, battery context, and walls. Its other settings were:

- charge bands 7 units wide;
- generated offset-style training layouts;
- 75% low-charge training starts;
- discount 0.99, actor and critic rates 0.25 and 0.20, GAE factor 0.95, clip ratio 0.20, and four epochs;
- 16,000 training episodes, with a checkpoint chosen on layout development cases;
- the V4 reward in the follow-up reward table.

| V4 final PPO round, seeds 9577 and 9587 | Default | Reward tuning only | Tuned configuration |
| --- | ---: | ---: | ---: |
| PPO | 0/32 | 0/32 | **32/32** |

The final evaluation crossed two offset floors, both items, and charges 13, 19, 45, and 48. Training excluded these two exact layouts and these exact charges. However, earlier policy and reward searches had used the same evaluation matrix. The 32/32 result therefore shows that the result repeats on fresh training seeds for that matrix. In native Python, the policy averaged 26.44 ticks and 17.19 energy units. A later run in the browser runtime also passed 32/32. It chose different checkpoints and averaged 21.25 ticks and 16.25 energy units. The matched native controls show that the reward alone did not produce a pass at the fixed budget. The final configuration combines the reward, the representation, the low-charge training, and the checkpoint selection.

### V5 — Scripted traffic timing

The first traffic follow-up gave 28/32 for Q-learning and 27/32 for SARSA. A second reserved test panel gave 31/32 for Q-learning and SARSA and 30/32 for PPO. Their four failures clustered in one case: carton at 18 charge units, with the replenishment robot released at tick 12.

The next round added a recharge credit and a compact encoding of the scripted robot's position and its interactions. It checked two other release timings and varied charges. Training ran for 11,000 episodes with varied starting charge and charge bands 6 units wide. It used the V5 reward in the follow-up reward table. Both tabular methods used learning rate 0.20, discount 0.995, exploration floor 0.01, decay fraction 0.60, and zero initial values. PPO kept its packaged settings.

| V5 traffic panel, seeds 9473 and 9479 | Default | Reward tuning only | Tuned configuration |
| --- | ---: | ---: | ---: |
| Q-learning | 0/32 | 2/32 | **32/32** |
| SARSA | 0/32 | 3/32 | 31/32 |
| PPO, separately fingerprinted run | 4/32 | 7/32 | 24/32 |

Within each stage, the Q-learning and SARSA rows share the simulator fingerprint, cases, seeds, reward, and tabular settings. Their packaged defaults differ. SARSA led the reward-only stage by one pass. When tuned, SARSA had lower mean time and energy, but Q-learning had one more incident-free completion, which ranks first. Q-learning averaged 29.91 ticks and 25.18 energy units. It had four movement denials and no stalls, depletions, or blocked moves. Both seeds passed all 16 cases.

PPO recorded more default and reward-only passes. However, its export has a different simulator fingerprint on the same named test panel. No DQN result exists for this final traffic panel. The matched tabular comparison and the all-pass result support the selection. The different PPO fingerprint and the missing DQN result limit any broader ranking.

### V6 — Two learning AMRs

The initial screen staged no orders in V6. The follow-up tested two changes. First, each robot observed a compact summary of the other robot. Second, each reward event went to the robot that caused it, instead of to a shared team total. The physical resolver still coordinated legal motion.

An early checkpoint comparison reached 13/16 for Q-learning and 11/16 for SARSA on the first reserved test panel. The follow-up then added a credit of 0.5 per unit of restored charge and tested fresh seeds on mixed starts. In training, the two robots had independently varied starting charge and ran separate policies. The tested charge pairs were 14/43 and 18/47 units, in both orientations and under both item assignments.

| V6 mixed-charge replication, seeds 9449 and 9461 | Default | Reward tuning only | Tuned configuration |
| --- | ---: | ---: | ---: |
| Q-learning | 0/16 | 2/16 | **16/16** |
| SARSA | 0/16 | 1/16 | 12/16 |

Among the default fits, SARSA ranked first on fewer depletions, with zero completions. Q-learning led the reward-only and tuned stages. The tuned Q-learning configuration used:

- 12,000 episodes;
- charge bands 5 units wide in the compact peer state;
- individual event rewards and development checkpoint selection;
- learning rate 0.18, discount 0.995, exploration floor 0.01, decay fraction 0.55, and zero initial values.

SARSA used the same budget, observation, and reward design, with learning rate 0.25, discount 0.99, exploration floor 0.03, and decay fraction 0.65. Q-learning staged both orders in all 16 trials. It averaged 38.88 ticks and 49.61 energy units, with no incidents or denials. SARSA averaged 1.75 staged orders and passed 12 trials. This comparison shows repeatable coordination between two learning robots under a shared resolver.

### V7 — Recurring fulfillment

In the initial screen, all four methods passed zero trials and staged zero orders. Extended single-table SARSA staged four orders in some development shifts but failed confirmation. An exploratory follow-up added individual event rewards, varied starting charge, and local peer context. It raised mean output to three orders per shift, against 1.25 for the matched team-reward configuration. Neither passed. Recharge and multi-step experiments also fell short.

A representation test then compared two SARSA configurations. SARSA (factored) sums base, charge, peer, and joint components to compute each action value. Experience in related charge and peer states updates the shared components through the same TD error. SARSA (single table) stores each action value in one table. In a 10,000-shift study, SARSA (factored) passed 6/8 on replication, while SARSA (single table) passed 0/8. Both policies trained with factored values staged four orders per shift. One carton-first burst shift stalled, and another depleted. The test held fixed the reward, exploration settings, charge exposure, peer encoding, evaluation cases, and training seeds. Only the value representation changed. The next round kept the factored action values.

The next round trained for up to 12,000 shifts. It kept learning rate 0.30, discount 0.995, exploration floor 0.01, decay fraction 0.50, zero initial values, and one-step updates. In training, each robot drew its starting charge from 22, 27, 32, 37, 42, 47, and 50 units. Confirmation used 50 units per robot. The follow-up reward table lists the V7 coefficients.

From episode 6,000, the experiment evaluated the frozen policy every 250 shifts on 12 development shifts. These shifts crossed the workload, the first item, and release offsets of 0, −2, and +2 ticks. Three development seeds passed 36/36 in total. Two other configurations also passed, and the chosen one had the shortest mean cycle time. The confirmation fits at seeds 8423 and 8443 selected episodes 12,000 and 11,500 on the development schedules.

| V7 SARSA, matched replication panel | Passes | Orders staged in eight shifts | Mean energy per shift |
| --- | ---: | ---: | ---: |
| Default | 0/8 | 0 | 91.90 |
| Reward tuning only | 0/8 | 6 | 54.40 |
| Tuned single-table control | 0/8 | 16 | 84.85 |
| Factored with final training policy | 8/8 | 32 | 103.55 |
| Factored with selected development checkpoint | **8/8** | **32** | 103.70 |

On replication, both the selected checkpoints and the final-training policies averaged four orders per shift. The selected checkpoints cut the mean cycle time from 29.75 to 29.44 ticks and used 0.15 more energy units per shift. The ranking puts time before energy. For seed 8423, the selected checkpoint is the episode-12,000 policy itself. The selected checkpoints also passed 8/8 on the early-release test panel, at a mean of 31.34 cycle ticks and 103.20 energy units. On both test panels, the selected configuration had no depletions, blocked moves, or stalls, and one isolated denial per panel. Both test panels used the same two trained seeds.

### Follow-up reward profiles

V0 and V1 kept the default reward coefficients in Section 3.2. The table gives the reward profiles for the later comparisons and selected configurations.

| Phase | Reward profile used for | Delivery / pickup / packing | Restored charge / new peak | Time / energy / blocked or denied / failure | Queue entry / return to charger |
| --- | --- | ---: | ---: | ---: | ---: |
| V2 | Selected SARSA configuration | 200 / 30 / 0 | 0 / 0 | 0.20 / 0.05 / 1 / 75 | — |
| V3 | Final multi-method comparison | 200 / 30 / 60 | 0 / 0 | 0.20 / 0.05 / 1 / 75 | — |
| V4 | Selected PPO configuration | 200 / 30 / 60 | 0 / 2 | 0.75 / 0.15 / 1 / 150 | — |
| V5 and V6 | Final multi-method comparisons | 200 / 30 / 60 | 0.5 / 0 | 0.50 / 0.05 / 1 / 100 | — |
| V7 | Selected SARSA configuration | 250 / 35 / 80 | 3 / 0 | 1 / 3 / 12 / 150 | 60 / 120 |

## 6.3 Robustness, efficiency, and scalability

**Robustness.** The test panels change the starting charge, the item assignment, the floor layout, and the timing of traffic or order releases. V4 shows two different things: transfer and replication. The final floors were new to the trained policies. However, we had already used the same case matrix to choose a reward. In V7, the shifted releases test how sensitive the policy is to the release schedule within an 80-tick shift. Replications near the original releases say little about very different demand patterns, larger floors, or larger fleets.

**Runtime agreement.** Native Python reproduced all eight fitted policy hashes and 96 evaluation records for V3–V6. The Pyodide browser runtime reproduced all 96 passes. V4 PPO chose different checkpoints in the two runtimes but passed every case in both. Appendix A gives the details.

**Efficiency.** We measured operational efficiency in simulation ticks and modeled energy. The records give training exposure in both episodes and ticks. A short mission ends sooner, so it uses fewer interactions for the same number of episodes. The results therefore describe each configuration at its stated training exposure. We did not measure training time, inference speed, memory use, or sample efficiency at a fixed interaction budget.

**Scalability.** Tabular states are easy to inspect, and factored components reuse experience across similar conditions. We did not test how transfer and training cost behave at larger state sizes.

## 6.4 Before-and-after comparison across all phases

The table below shows the selected configuration of each phase before and after refinement, on the same test panel. "Default" and "Reward tuning only" use the selected method's packaged settings at the follow-up's own budget. "Tuned configuration" is the final selection.

| Phase | Selected method | Test panel trials | Default | Reward tuning only | Tuned configuration | Main changes in the tuned configuration |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| V0 | Q-learning | 4 | 4/4 | 4/4 | 4/4 | None needed. |
| V1 | Q-learning | 8 | 8/8 | 8/8 | 8/8 | Budget raised from 180 to 480 episodes; 4/8 at 180 episodes in the initial screen. |
| V2 | SARSA | 16 | 0/16 | 0/16 | 16/16 | Charge bands, varied starting charge, 2,900 episodes. |
| V3 | SARSA | 16 | 0/16 | 3/16 | 16/16 | Service credits, charge bands, varied starting charge, new learner settings. |
| V4 | PPO | 32 | 0/32 | 0/32 | 32/32 | Top-up credit, target-relative inputs, factored action preferences, low-charge training, checkpoint selection. |
| V5 | Q-learning | 32 | 0/32 | 2/32 | 32/32 | Compact traffic state, recharge credit, 11,000 episodes. |
| V6 | Q-learning | 16 | 0/16 | 2/16 | 16/16 | Individual event rewards, compact peer state, charge bands, checkpoint selection. |
| V7 | SARSA | 8 | 0/8 | 0/8 | 8/8 | Factored action values and checkpoint selection. Orders staged rose from 0 to 32. |

**What worked and why.** After V1, a tuned reward alone never cleared a test panel. For the selected methods, it raised passes by at most three. PPO in V3 gained the most from the reward alone, from 0/16 to 7/16. The large gains came from changes that matched a diagnosed failure. Charge bands fixed sparse experience at exact charge levels in V2 and V3. Target-relative inputs and the top-up credit fixed early departures and charger loops in V4. Individual event rewards gave each robot clear credit in V6. Factored values let V7 share experience across recurring service and peer situations. In V4–V7, several changes arrived together. The results support each final configuration as a whole, but they do not isolate the effect of each change.

**What did not work.** More training alone did not fix the V4 charging failures: 24,000 episodes gave only 10/16. In the initial screen, the higher time and energy costs produced no full pass after V0. In V7, the tuned single-table control staged 16 orders in eight shifts but passed none.

Among the four methods compared in Section 5.3, only V0 cleared a full confirmation panel in the initial screen, and tuning changed the pass count only for V5 PPO, from 0/8 to 1/8. [Method-level screening results on GitHub](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/derived/common-screen.csv)

# 7. Results, Evaluation and Discussion

## 7.1 Selected policies and supporting evidence

Every phase has a configuration that passed all of its confirmation trials. Appendix A maps each selection to its archived run and trial records. [Evidence index on GitHub](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/README.md)

| Phase | Final selected configuration | Confirmation outcome | Reason for selection |
| --- | --- | --- | --- |
| V0 | **Q-learning** as representative, tied with **SARSA** | 4/4 each at 7.00 ticks and 7.00 energy units | Both methods tied on the full ranking. The study used Q-learning as the representative. |
| V1 | **Q-learning, packaged defaults at 480 episodes** | 8/8 at 14.00 ticks and 13.20 energy units | Passed both items from both alternate starts on each seed, with no reward or setting change. |
| V2 | **SARSA with varied starts and 4-unit charge bands** | 16/16 plus 8/8. The larger panel averaged 20.38 ticks and 17.48 energy units. | Charge bands passed every case. The exact-charge controls passed one case each. |
| V3 | **SARSA with service credits and varied charge bands** | 16/16 at 23.38 ticks and 18.38 energy units | Tied tuned PPO on passes. Used 2.75 fewer ticks and 2.75 fewer energy units on the same panel. |
| V4 | **PPO** with factored action preferences, top-up credit, and a layout checkpoint | 32/32 at 26.44 ticks and 17.19 energy units in native Python | Passed every case on two floors excluded from training, at four charge levels. |
| V5 | **Q-learning with compact traffic state and recharge credit** | 32/32 at 29.91 ticks and 25.18 energy units | Its all-pass result outranked the faster SARSA result with one failure. |
| V6 | **Q-learning with individual event rewards and a fleet checkpoint** | 16/16 joint missions at 38.88 ticks and 49.61 energy units per mission | Staged both orders in every mixed-charge trial, with zero denials. |
| V7 | **SARSA** with factored action values and a development checkpoint | 16/16 across two panels, with four orders staged per 80 ticks | Factoring raised completed work. Checkpoint selection slightly cut cycle time at equal throughput on replication. |

Each selected configuration trained on its own phase only. In V2–V7, the initial configurations fell short of clearing their confirmation panels, so the final selections came from the phase-specific follow-ups.

## 7.2 Achievement of the research objectives

**Objective 1: fixed-floor competence (met).** In V0, Q-learning and SARSA tied on route success and efficiency. In V1, the default Q-learning configuration learned to tell the item assignments apart and to act from alternate starts when given a larger budget. The result depends on the starts and fits. The first V1 screen passed only half the cases.

**Objective 2: constraints and reliability (met for the tested cases).** Varied charge and charge bands made the V2 and V3 results hold across the tested low and high charges. In V3, several methods improved with the reward change alone, and PPO led that stage. After both cleared the panel, tuned SARSA was more efficient than tuned PPO. V4 showed transfer to two exact layouts that training excluded, under the same service workflow. V5 and V6 passed the tested traffic and two-robot checks. Both improved greatly over their default and reward-only controls at a fixed budget. Some later configurations changed several things at once. The evidence supports the selected policies, but it does not separate the effect of each change.

**Objective 3: shift operation (met, with a capacity gap).** The final V7 policy and the deterministic dispatcher both staged four orders per shift, which is 5.00 orders per 100 ticks. Both left two orders unfinished under paced demand and eight under burst demand. The matched comparison therefore shows the actual shift output and a capacity gap under burst load.

| V7 test panel and controller | Passes / trials | Staged per shift | Mean cycle ticks | Mean packing queue ticks per shift |
| --- | ---: | ---: | ---: | ---: |
| Replication, releases +1 tick, selected SARSA | 8/8 | 4.00 | 29.44 | 7.13 |
| Replication, deterministic dispatch | 4/4 | 4.00 | 28.56 | 8.50 |
| Initial, releases −3 ticks, selected SARSA | 8/8 | 4.00 | 31.34 | 7.50 |
| Initial, deterministic dispatch | 3/4 | 4.00 | 30.00 | 8.50 |

The dispatcher runs each distinct schedule once. Each learned row applies the same schedules to two fits. The dispatcher had shorter cycle times on both test panels. It also recorded one depletion, in the early-release, carton-first, paced case. SARSA had shorter queue waits and zero depletions on the tested panels. Queue wait is the part of an order's time spent in the packing queue. Cycle time runs from release to staging. Throughput was equal under each matched schedule.

## 7.3 Practical implications

The results show which operating constraints most need measurement. V2 and V3 show the value of checking departure charge alongside task progress. V4 shows that a known workflow must be tested again when station positions change. In V5, a movement denial can be a one-tick conflict that the resolver handles without a stall. In V7, a short packing queue can coexist with a large amount of unfinished demand. Operators would need assignment, service, and order-completion measures together to diagnose a capacity gap.

Use in a real facility would need calibrated travel, service, charging, and demand data. It would also need independent checks of safe execution, monitoring, human oversight, and a fallback dispatch policy. The simulation results can guide those tests.

## 7.4 Limitations and threats to validity

- **Search effects.** The baseline and reward-only comparisons paired all four methods on the same cases and budgets. Tuning used method-specific search spaces. Later searches also changed the training exposure and the representation. A chosen reward can favor methods whose representation or exploration happens to suit it. The final choices are the best tested configurations under this search and ranking.
- **Few independent fits.** Many final test panels apply several cases to only two fitted seeds. In V2 and V7, both test panels reuse the same fits. The all-pass counts describe observed coverage. They do not estimate the failure rate in a real facility.
- **Case reuse and software differences.** Training excluded V4's offset cases, but reward development reused them. In V3, the DQN row comes from a separate export with a different simulator fingerprint. In V5, the PPO row has the same issue. In V4, the native and browser runtimes chose different checkpoints, although both passed every case. Appendix A records how the evidence was paired.
- **Method coverage.** The initial screen covered four methods, and several phase-specific follow-ups compared a smaller set. The final results establish which tested configurations met each panel's pass criterion. A comparison across all four methods on the final panels remains open.
- **Simulation scale.** Energy is synthetic, the layout is small, congestion follows modeled rules, and V7 stops at 80 ticks. The study covers two item types and at most two learning robots. Sustained operation, larger fleets, computing cost, and physical safety need separate evidence.

# 8. Conclusion and Future Work

## 8.1 Conclusion

This study found a scratch-trained policy that met the pass criterion in every phase from V0 to V7. The objectives were met as follows:

- **Objective 1.** Q-learning tied SARSA for first in basic navigation (V0, 4/4 each) and led item-aware pickup on the matched retry (V1, 8/8 at 480 episodes).
- **Objective 2.** SARSA led the charging and packing comparisons (V2 and V3, 16/16 each). PPO with factored action preferences passed the transfer tests on new layouts (V4, 32/32). Q-learning passed the scripted-traffic and two-robot missions (V5, 32/32; V6, 16/16).
- **Objective 3.** SARSA with factored action values and checkpoint selection staged four orders in every tested V7 shift (16/16). The deterministic dispatcher matched that output and completed its staged orders faster on average.

The most useful improvements each answered a diagnosed failure. Charge bands fixed sparse experience at exact charge levels. Inputs relative to the target and the top-up credit fixed the transfer and charging failures. Factored action values let SARSA share experience across recurring service and peer situations. These changes produced working configurations under the tested simulation rules. Each one also has a direct comparison with its default control.

The main limitations are the small number of independent fits, the reuse of some cases during development, and the bundling of several changes in the later configurations.

## 8.2 Future work

1. Reserve new layouts and demand schedules before any tuning. Fit more independent seeds to measure transfer beyond the current case matrices.
2. Compare the four shortlisted methods and additional policy-gradient methods on new matched panels for the later phases. Hold the interaction budget and tuning effort constant. Compare a shared reward with rewards tuned for each method to measure how much each method depends on its reward.
3. Test each final refinement on its own. In V4, separate the top-up credit from the representation and the checkpoint. In V5 and V6, separate the local encoding, the recharge credit, and the training charge. In V7, test factoring under a longer shift and a wider range of arrival patterns.
4. Evaluate multi-hour synthetic workloads and larger fleets with dispatch, queue, and starvation measures. Check whether the backlog grows under sustained demand.
5. Calibrate the simulator with measured warehouse travel, charge, order, and station times. Then validate the simulator and the operating safeguards on separately collected data.

# References

- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature, 518*, 529–533. DOI 10.1038/nature14236.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms*. arXiv:1707.06347.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*, 279–292. DOI 10.1007/BF00992698.
- Wurman, P. R., D’Andrea, R., & Mountz, M. (2008). Coordinating hundreds of cooperative, autonomous vehicles in warehouses. *AI Magazine, 29*(1), 9–19. DOI 10.1609/aimag.v29i1.2082.
- Warehouse RL Lab. (2026, December 8). *Hint-free warehouse simulation study* [Simulator source and generated trial records]. Appendix A identifies the commit, manifests, and run files.

# Appendices

## Appendix A — Run settings and provenance

The GitHub repository hosts the run configurations, episode logs, policy hashes, and trial records. The table links to the archive for each phase, and the file inventory lists the paths within each archive. The `config_json` in each fit record gives the full configuration. The runtime reference used simulator source commit `c3e3e61`. [Evidence index on GitHub](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/README.md) · [Archive file inventory on GitHub](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/file-inventory.csv)

| Phase | Run evidence on GitHub | Confirmation training seeds and test panel | Simulator SHA-256 prefix in the recorded evidence |
| --- | --- | --- | --- |
| V0 | [Initial screening archive](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/raw/common-screen.tar.xz) | 7103 and 7109 on `initial`, two starts each | `4bda75b1869f` |
| V1 | [V1 retry and service-credit trials](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/raw/v1.tar.xz) | 7203 and 7209 on `replication`, two starts × two items each | `4bda75b1869f` |
| V2 | [V2 charging trials](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/raw/v2.tar.xz) | 7901 and 7907 on `charging-validation` and `replication` | `614b3a7d3d0d` in the original manifest and `f2cd8acf8c78` in the deployed-runtime reproduction family |
| V3 | [V3 operations and matched DQN trials](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/raw/v3.tar.xz) | 9413 and 9421 on `operations-confirmation`, both items × four charges each | `c33c5ab7820a` for the locked records and `93e70dace5d8` for DQN |
| V4 | [V4 layout transfer and charging trials](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/raw/v4.tar.xz) | 9577 and 9587 on `offset-transfer`, two floors × both items × four charges each | `8e449a5c8dc0` |
| V5 | [V5 traffic trials](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/raw/v5.tar.xz) | 9473 and 9479 on `traffic-validation`, two release ticks × both items × four charges each | `93e70dace5d8` for the tabular fits and `aa74ad5be991` for PPO |
| V6 | [V6 fleet trials](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/raw/v6.tar.xz) | 9449 and 9461 on `operations-replication`, two charge pairs × two assignments × two charge orientations each | `93e70dace5d8` |
| V7 | [V7 shift trials and dispatcher comparison](https://github.com/ngyinhao/machine-learning/blob/ed591ee0c83926a5d52760087bb60d02c3d38566/docs/report/evidence/2026-12-08-bmds2114-hint-free/raw/v7.tar.xz) | 8423 and 8443 on `replication` and `initial`, two workloads × two first items per panel | `f2cd8acf8c78` in the selected-policy reproduction files |

**Initial screen.** The manifests record development seeds 6101 and 6113, confirmation seeds 7103 and 7109, Python 3.13.9, a default training budget of 180 episodes or shifts per fit, source revision `90ea89423511a6e9be28d713b4eae5aa0513087f`, and simulator fingerprint `4bda75b1869f…`. The V1 retry uses development seeds 6201 and 6213. To identify which stages reused a fit, match `configuration` and `fit_id` in the fit records.

**Runtime reproduction.** The V3 archive contains the V3–V6 reproduction summary, and the corresponding phase archives contain the per-seed configurations. Native Python 3.13.9 reproduced all eight fitted policy hashes and 96 native evaluation records in dashboard-style batches. Pyodide 314.0.8 reproduced all 96 passes. V3 SARSA, V5 Q-learning, and V6 Q-learning matched the native policy hashes and trial records. The V4 PPO checkpoints for seeds 9577 and 9587 were 14,250 and 11,250 in Pyodide, and 15,750 and 9,750 in native Python. A signed-in V4 seed-9577 run reproduced the browser checkpoint and 16/16 cases. Earlier Site v31 evidence records exact case reproduction of V2 seed 7901 on the varied-charge panel and V7 seed 8443 on the replication panel. Site v31 was deployed on 8 December 2026 at 18:43 SGT from site source `250fba52a035f675e8e6a9ab272d2f9331b3dec4`.
