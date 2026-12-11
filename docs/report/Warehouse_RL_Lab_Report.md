---
title: Learning to Fulfill Warehouse Orders
subtitle: A Hint-Free V0–V7 Reinforcement Learning Study
date: "8 December 2026"
---

# Abstract / Executive Summary

Autonomous mobile robots must deliver the correct items while managing battery charge, packing access, and shared aisles. This study evaluated learned movement in eight increasingly complex warehouse simulations. Four implementations entered a matched default, reward-only, and tuned screen. A companion study evaluated REINFORCE and the site's A2C-related Actor–Critic under the same simulator and cases, tuning their training budgets. Each fit started from scratch. Only V0 met its acceptance criterion in the expanded screen. Q-learning, SARSA, REINFORCE, and Actor–Critic tied on the V0 ranking at 4/4 each. Targeted experiments found passing configurations for the other phases. Q-learning passed 8/8 in V1. SARSA passed 16/16 in V2 plus 8/8 on a second charge panel. In the four-method V3 follow-up, SARSA and PPO each passed 16/16, with SARSA leading on time and energy. Factored PPO passed 32/32 in V4 on two floors excluded from training. Q-learning passed 32/32 in V5 and 16/16 in V6. Factored SARSA with development checkpoint selection passed 16/16 in V7, staging four orders per 80-tick shift. Deterministic dispatch matched that throughput and had shorter mean order cycle times. Different search budgets, representations, and training conditions constrain broader rankings.

# 1. Introduction and Problem Statement

## 1.1 Warehouse problem

An autonomous mobile robot (AMR) with a short path to staging can still fail an order by collecting the wrong item, bypassing packing, or depleting its battery. Shared stations add conflicts between individually reasonable movements. A shift introduces a different capacity question because orders continue arriving after the first valid delivery. The movement policy must repeatedly get robots through the service sequence while the warehouse applies dispatch, inventory, and traffic rules.

## 1.2 Research question and objectives

**Research question.** Which scratch-trained policy configurations learned reliable and efficient movement as the simulated warehouse progressed from one-way delivery to recurring two-robot fulfillment, and what evidence justified selecting each configuration?

1. Establish fixed-floor routing and item-aware pickup in V0–V1 and measure delivery time and energy.
2. Test how charging, packing, unfamiliar layouts, scripted traffic, and two learning robots affect valid completion in V2–V6. Use paired reward or training comparisons to explain what improved.
3. Evaluate recurring fulfillment in V7 against deterministic dispatch under the same order releases. Measure staged orders, order cycle time, incidents, and unfinished work.

## 1.3 Scope

The experiments use synthetic orders for two stock-keeping units (SKUs), discrete-time grid movements, modeled services, and up to two learning AMRs. Order assignment and collision resolution are implemented as simulator rules. The learners select movement and waiting; the simulator checks the conditions for each service. The measured outcomes concern those modeled operations. The report uses the 8 December 2026 scratch study as its experimental evidence. Earlier route-guided or warm-started work is documented as historical pilot material in Appendix E.

# 2. Background and Related Work

## 2.1 Warehouse routing and control

Wurman, D’Andrea, and Mountz (2008) describe warehouse fulfillment as coordinated vehicle, assignment, and station work. The simulator adopts that workflow structure at small scale. A valid model-based route checks feasibility in the mission phases. A joint reference handles the modeled interactions of two robots in V6. In V7, deterministic dispatch faces the same releases and uses the simulator’s conflict resolver and packing rules. Its results provide an operating benchmark for recurring work.

## 2.2 Six course methods

| Method | Learning mechanism | Warehouse comparison and implementation |
| --- | --- | --- |
| Q-learning | Off-policy temporal-difference control. The target uses the largest value among legal next actions. | A tabular reference for fixed, discrete observations. A new state combination generally needs its own evidence. |
| SARSA | On-policy temporal-difference control. The target uses the next action sampled under the training policy. | A direct comparison with Q-learning under a similar table and exploration design. The later factored version shares action-value components across related observations. |
| DQN | A neural network estimates one value per action. Replay and a target network support updates. | Provides shared parameters across warehouse feature vectors. The project's small network and training schedule define the implementation tested. |
| REINFORCE | Samples from a learned policy, then updates it using discounted returns from the completed trajectory. | The site uses masked tabular softmax preferences, rewards scaled by 100, and a running scalar return baseline. Sparse staged-order rewards make return variance a concern. |
| A2C and the site's Actor–Critic | Advantage-based actor–critic updates the policy using an estimate of improvement over a value baseline. | The site’s `ActorCritic` uses tabular softmax preferences and a tabular critic. Each transition uses the one-step TD error with critic step size 0.20 and actor step size 0.25 before the discount multiplier. Published synchronous A2C aggregates worker rollouts before updates. The site implementation represents the one-step advantage idea with a different update and execution design. |
| PPO | Updates an actor over collected trajectories using generalized advantage estimation and clipping to limit policy changes. | The single-AMR experiment used tabular PPO or factored layout PPO. Fleet PPO used local actors and critics, with a team reward in the common screen. |

Q-learning and SARSA implement the distinct TD targets described by Watkins and Dayan (1992) and Sutton and Barto (2018). The warehouse DQN adapts the prediction, replay, and target-network ideas of Mnih et al. (2015). Williams (1992) provides the policy-gradient basis for REINFORCE. Mnih et al. (2016) and OpenAI (2017) provide the actor–critic and synchronous A2C context. The clipping objective is from Schulman et al. (2017).

# 3. Dataset / Environment and Exploratory Analysis

## 3.1 Warehouse progression

The original 10 × 10 floor has home at B6, carton at C3, refill at H9, packing at H6, and dock or staging at I6. Rows and columns identify cells. A move consumes one synthetic energy unit. Waiting and denied movement consume 0.2 units where the energy model applies. V2–V7 have 50-unit batteries. The standard start is full charge, and V2–V6 offer a 12-unit low-charge condition. An eligible charger wait adds one charge unit up to capacity. V0–V6 have a 100-tick mission horizon. V7 always runs for 80 ticks.

| Phase | Task and change from the preceding phase | Operational reference or stress case |
| --- | --- | --- |
| V0 | One loaded AMR delivers at the dock. Arrival ends the mission. | The standard B6 start has a seven-tick route. The two confirmation starts have six- and eight-tick routes. |
| V1 | The AMR starts empty, visits the assigned carton or refill bay, waits to pick, and delivers. | Both item assignments and two alternate confirmation starts. |
| V2 | The AMR can wait at home to charge. Available battery constrains movement and service. | Both items at two low and two high reserved charges in the focused study. |
| V3 | The picked item must be packed before it can stage. | Both items crossed with reserved charge levels. The workflow checks depend on the recorded service sequence. |
| V4 | The same workflow runs with changed aisles and station geometry. | Original and parallel layouts support development. Generated training floors increase variation. Two exact offset geometries are reserved from training in the final fit. |
| V5 | A scripted replenishment robot crosses part of the work route. A resolver handles conflicting requests. | Vary the script’s starting tick while preserving the same route, speed, and priority rules. |
| V6 | Two learning AMRs start with different item assignments and separate chargers. They share aisles, packing, and staging. | Both item orientations and mixed-charge orientations. The joint mission ends only when both orders stage or the simulation terminates. |
| V7 | A dispatcher assigns released orders to eligible AMRs and reserves stock. FIFO packing uses two queue bays and three ticks of service. An AMR that has staged returns to its charger before it becomes available for another assignment. | Six paced or twelve burst releases with alternating items. The first item and post-zero release timing vary by case. |

## 3.2 Data generation and records

All measurements come from seeded simulation. A fit has one training configuration and seed. A training row describes one episode or shift with the realized event outcomes and reward account. An evaluation row describes one frozen policy on one case with a separate evaluation seed and a recorded scenario. A summary pools evaluation rows across a stage and configuration. The manifests give simulator fingerprints, fit IDs, seeds, and panel identities. Failed and timed-out trials remain in the denominator. A missing pickup or packing tick records an unreached or inapplicable service.

## 3.3 Exploratory findings

Sparse success made training return a weak proxy for operational readiness. A legal-uniform action diagnostic over seeds 0–255 registered pickup in 52 of 256 V6 trials and 52 of 256 V7 trials. It staged zero orders in V6 and one order in a single V7 shift. The 180-episode screen established the same broad pattern across the four shortlisted methods. After V1, most default fits rarely reached the terminal reward. Event-level failure signatures informed the refinements in Section 6. The selected policies were evaluated separately with learning disabled.

# 4. Methodology and System Design

## 4.1 Workflow and responsibilities

The simulator advances the order, stock, service, and movement state after each tick. The controller receives an observation and chooses one of the legal moves or Wait. In V6 and V7, both robots make requests before the simulator resolves them. A same-destination contest, a conflicting move, and a repeated stall can affect the recorded outcome differently. V7's dispatcher continues releasing and assigning work during the shift, so two movement policies can face the same release schedule and receive different realized assignments as robots become available at different times.

## 4.2 Experiment stages

1. Fit each shortlisted learner from scratch with the phase default reward and packaged settings. Compare frozen development cases and nominate the provisional leader.
2. Test alternative rewards on that leader while holding its original learner settings and budget fixed. Keep the default reward when it ranks first or ties the selected result under the comparison rule.
3. Apply the chosen phase reward to all four learners at their default settings. This is the reward-only stage.
4. Keep the chosen reward fixed while searching the stated learner options. Some candidates changed episode budget, charge exposure, or observation encoding. The tuned stage identifies a configuration, including any of those changes.
5. Retrain the selected stage configurations on fresh seeds and evaluate on matched confirmation cases. Reuse a fit when two stages resolve to the same configuration. Pursue phase-specific follow-ups when the best common-screen configuration misses the operational requirement.

## 4.3 Controls and comparability

Within each common-screen phase, the environment dynamics, available actions, base task inputs, pairing seeds, and evaluation cases were fixed. The initial budget was 180 episodes or shifts per default fit. Reward-only fits kept the default learner settings and budget. The common screen deliberately included two- and threefold budget candidates for single-robot PPO and a low-charge training option in the battery-enabled mission phases. Equal episode budgets can yield different interaction counts when runs terminate early. The experiment records actual training ticks separately.

The two-method extension used the original simulator fingerprint, phase rewards, dynamics, training seeds, evaluation seeds, cases, and ranking. It fit REINFORCE and Actor–Critic at 180 episodes for the default and reward-only stages. With learner coefficients fixed and the selected reward held constant, it compared 180, 360, and 540 episodes on development cases. Confirmation retrained the selected budgets on the original fresh seeds. The extension did not reopen the four-method reward selection or reproduce the shortlisted methods’ larger follow-ups.

The 480-episode retry changed training seeds and cases as well as the budget and tested reward alternatives. Later targeted comparisons explicitly identify matched controls and larger training exposures. Direct differences between baseline, reward-only, and tuned stages apply within a documented panel. The later success counts use their own seeds and panels. Training never continued from a preceding phase’s policy.

## 4.4 Observations, legal actions, and reward

**Actions and observations.** The action set is Up, Right, Down, Left, and Wait. The action mask comes from walkability and whether the robot can act. Wait can pick the assigned item, perform packing, or charge in the appropriate cell and workflow state. V0 uses position and delivery state. V1 adds the assignment and cargo progress. V2 adds charge. V3 adds packing progress. V4 uses floor geometry and station relations. V5 adds information about scripted traffic. V6 and V7 give each learner local position, peer context, active target or order progress, charge, and legal actions in the representation applicable to that learner. Compact tabular state can omit a distant peer. The candidate implementations encode these inputs through state keys or features suited to the learner. The same physical task can therefore yield different representations.

**Meaning of hint-free.** Fits start with fresh tables or model weights. They use legal actions and supplied observations. Route demonstrations, copied policies, route-biased exploration, action priors derived from a route, and route-progress shaping are excluded. Station coordinates, charge, and credited service events remain available through the defined environment. Deterministic references generate separate diagnostic comparisons. Their actions do not enter the scratch fits.

**Reward formula.** Let $D,P,K$ count valid delivery, pickup, and packing events on a tick. Let $C$ be charge restored, $U$ be charge added above the previous episode peak, and $E$ be energy spent. Let $A,B,F$ represent the charged time, blocking or denial, and failure events used by that phase. Per-tick reward is

$$
r_t = w_D D + w_P P + w_K K + w_C C + w_U U - c_T A - c_E E - c_B B - c_F F .
$$

V0–V5 charge time per tick and apply the failure penalty on timeout or depletion. V6 aggregates per-robot events under the default team reward and applies the fleet terminal failure charge. V7 adds queue-entry credit $w_Q Q$ and return-to-charger credit $w_R R$, charges time by the active count, and uses denial and depletion counts for the corresponding penalties. Each shift ends at tick 80. Total training return sums tick rewards. A larger coefficient can raise return without raising the number of orders staged.

The common screen started with the default reward coefficients below. Section 6.3 lists the profiles used in the later phase-specific follow-ups.

| Phase | Delivery / pickup / packing | Restored charge / new peak | Time / energy / blocked or denied / failure | Queue entry / return to charger |
| --- | ---: | ---: | ---: | ---: |
| V0–V5 | 100 / 0 / 0 | 0 / 0 | 0.20 / 0.05 / 1 / 100 | — |
| V6 | 50 / 0 / 0 | 0 / 0 | 0.20 / 0.05 / 1 / 100 | — |
| V7 | 50 / 0 / 0 | 0 / 0 | 0.20 / 0.05 / 0 / 50 | 0 / 0 |

## 4.5 Evaluation and selection

A V0–V6 trial passes if the mission completes with zero depletions, blocked moves, and stall ticks. V6 requires both orders in the same trial. V7 requires at least four staged orders within 80 ticks and the same zero-incident conditions. The separate movement-denial count is a tie-break and diagnostic. A denial need not produce a failed trial. The configuration satisfies its panel only when every trial passes.

The comparison sorts configurations by mean pass indicator, mean completed orders, fewer depletions, lower time cost, lower modeled energy, and fewer denials, in that order. Mission failures receive a 101-tick ranking cost. A completed mission uses elapsed ticks. In V7 the ranking cost is mean cycle time of staged orders in the shift, with 80 ticks as the cost of a shift with zero staged orders. A shorter cycle among a few orders cannot outweigh a throughput deficit under this rule. Any remaining tie is reported, even if one configuration was advanced as the representative for an experiment. The training seed is the independent fit unit. Trials sharing a fitted policy expand case coverage.

## 4.6 Dashboard and visual interpretation

Warehouse RL Lab lets the researcher import a run configuration, train from scratch, export episode histories, and execute the frozen policy on a named study panel. The floor replay shows service order, charge, movement, and conflict events. The training curve helps locate sparse progress and instability. A replay illustrates a particular case. The formal comparisons come from the complete, paired frozen trial exports. Appendix D gives the reproduction sequence.

# 5. Part A — Identifying and Selecting Promising Models

## 5.1 Shortlist and defaults

The original benchmark reserved two slots for discrete tabular methods whose TD targets differ, one for a shared nonlinear action-value model, and one for a clipped policy-optimization method. Q-learning, SARSA, DQN, and PPO filled those roles. The shortlist kept the initial search tractable. The companion comparison covered the two remaining course methods by testing REINFORCE and the site's A2C-related Actor–Critic. It used the same default and reward-only protocol and varied only the training budget during tuning.

| Learner | Packaged settings for the common screen |
| --- | --- |
| Q-learning | Single AMR: learning rate 1.00, discount 0.85, exploration floor 0.02, decay fraction 0.85, initial value 100. Fleet defaults use learning rate 0.25, discount 0.98, initial value 0, and the same exploration schedule. |
| SARSA | Learning rate 0.25, discount 0.98, exploration floor 0.05, decay fraction 0.80, initial value 0. One-step updates. |
| DQN | Discount 0.98, exploration floor 0.05, decay fraction 0.80. The implementation uses two 16-unit hidden layers and five outputs, a 5,000-transition buffer, rewards scaled by 100, and a target-network refresh every 250 interactions. |
| REINFORCE | Discount 0.98, actor step coefficient 0.12, and running scalar baseline update coefficient 0.05. Updates run after the episode. |
| Actor–Critic | Discount 0.98, tabular critic rate 0.20, and actor step coefficient 0.25. Updates run after each transition. |
| PPO | Single AMR: actor rate 0.25, critic rate 0.20, discount 0.98, advantage factor 0.95, clip ratio 0.20, four epochs. Fleet: actor rate 0.002, critic rate 0.005, three epochs, ten episodes per update, and the same discount, advantage factor, and clip ratio. |

## 5.2 Experimental setup and metrics

The following baseline uses 180 episodes per fit and includes both the original shortlist and the subsequent two-method extension. Each row uses the same phase reward for all six methods. For each phase, the original four-method screen used development trials to choose a provisional leader. The reward search tested different coefficients with that learner's settings held fixed. Section 4.5 gives the ranking applied to confirmation.

## 5.3 Baseline results and comparison

The baseline counts can be regenerated from the archived trial rows. [Common-screen data](evidence/2026-12-08-bmds2114-hint-free/derived/common-screen.csv)

Every passing trial required zero battery depletions, blocked moves, and stall ticks. V0–V6 had a 100-tick mission limit, and V7 had an 80-tick shift. A resolved movement denial could still occur in a passing trial. Each score counts passes out of all confirmation trials for that method and phase, including timed-out trials.

| Phase | Required outcome for one pass | Q-learning | SARSA | DQN | REINFORCE | Actor–Critic | PPO | Baseline confirmation leader |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| V0 | Reach the dock with the preloaded item. | 4/4 | 4/4 | 2/4 | 4/4 | 4/4 | 4/4 | Q-learning, SARSA, REINFORCE, and Actor–Critic tied at 7 ticks and 7 energy units. |
| V1 | Pick the assigned item and deliver it to the dock. | 4/8 | 2/8 | 0/8 | 0/8 | 0/8 | 4/8 | Q-learning tied PPO on passes and had lower ranking time and energy. |
| V2 | Pick and deliver the assigned item within the battery limits. | 0/8 | 0/8 | 0/8 | 2/8 | 1/8 | 0/8 | REINFORCE led on passing trials, with both from seed 7109. |
| V3 | Pick, pack, and stage the assigned item in order. | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | DQN led on fewer depletions. |
| V4 | Pick, pack, and stage the assigned item on the trial layout. | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | DQN led with zero depletions. |
| V5 | Pick, pack, and stage the assigned item while sharing aisles with scripted traffic. | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | REINFORCE staged the only order, in a trial that failed the incident checks. |
| V6 | Stage both robots’ assigned orders in the same mission. | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | DQN led on fewer depletions. |
| V7 | Stage at least four orders during the 80-tick shift. | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | PPO led with zero depletions. |

V0 showed that five implementations could reach the dock consistently. V1 exposed a seed and start-position gap even for the nominal leader. V2’s three baseline passes were split across REINFORCE and Actor–Critic. Neither covered both seeds.

## 5.4 Error, pattern, and feature analysis

Lower depletion in V2–V6 could reflect waiting or circling without completing the task. A DQN timeout at 100 ticks may repeatedly recharge at home and record zero pickup, as observed in the tuned V3 fit at seed 9413. A post-pickup V4 depletion implicates a different decision about departing with adequate charge. In V5 the same script can grant different movement requests by release time, so grouping trial rows by charge and timing makes congestion failures easier to localize. In one V7 retry, tuned PPO averaged 15 stalls per shift compared with 2.5 for default PPO. Both staged zero orders. These distinct failure signatures motivated recording intermediate services, charge context, and movement outcomes alongside the primary completion measures.

## 5.5 Provisional leaders

PPO recorded a development pass in V2 and V3. DQN led V4–V6 and PPO led V7 on secondary measures in development, with zero passes in those phases. The budget-only extension used the phase rewards already chosen in the four-method screen. A full-panel pass was required for final selection. Section 7.1 shows the provisional leaders alongside the final selections.

# 6. Part B — Refining the Model / System

## 6.1 Refinement strategy

**Reward tuning only** evaluates the reward chosen in the reward search with the default learner settings and training setup for that comparison. A default reward can be retained. **Tuned configuration** evaluates the selected learner or training setup with that reward held fixed. Depending on the phase, tuning could change hyperparameters, training budget, starting-state exposure, observation encoding, or checkpoint selection.

The 180-episode screen tested one-at-a-time increases of 50% in the time or energy cost. This tested whether more expensive delay or travel could move a learner toward an efficient mission without changing service semantics. The 480-episode retry tested doubled delivery credit and halved failure cost as distinct alternatives. The next two service screens used 180 and 320 episodes as their baseline budgets and tested pickup and packing credits of 5, 20, and 60. The wider screen also tested pickup and packing separately. These credits ranged from small intermediate incentives to amounts comparable to completion credit in the fleet phases. A low depletion or stall count with zero completed orders could decide an exploratory ranking, so the operational pass requirement remained the condition for final selection.

The common screen’s tabular search compared learning rates 0.12 and 0.45 with exploration floors 0.10 and 0.05, respectively. DQN tested exploration floor and decay-fraction pairs of 0.10/0.60 and 0.20/0.90. Single-robot PPO tested two and three times the episode budget. Fleet PPO tested actor rates 0.004 and 0.008 with rollouts of five and ten episodes, respectively. The low-charge candidates tested whether explicit experience with recharging helped at departure. Later screens extended these choices with larger milestones, a longer discount horizon, zero tabular initialization, compact charge encodings, and additional training. Section 6.2 reports the initial screen, and Section 6.3 explains what prompted each follow-up.

## 6.2 Initial screening results

The initial screen compared six methods on matched confirmation cases within each phase. The default budget was 180 episodes or shifts per fit. A cell reports passes divided by frozen trials. Change is the tuned minus default number of passes. REINFORCE and Actor–Critic tuned only the episode budget using the companion protocol in Section 4.3. The same reward was retained in seven phases. In V5 the energy coefficient changed from 0.05 to 0.075.

Section 6.1 describes the settings tested in the common screen. Appendix A points to the exact fit configurations, including the chosen reward coefficients and learner settings, and the trial rows used to audit the 144 pass counts and denominators below. [Common-screen data](evidence/2026-12-08-bmds2114-hint-free/derived/common-screen.csv)

The chart pools the six methods within each phase in the initial screen. The bars show pass rates, and their labels give the number of passing trials out of the total. “Tuned” refers to the tuned configuration stage of this screen.

![Initial-screen confirmation pass rates for the default and tuned configurations in V0 through V7. V6 and V7 each had 0 of 48 passes in both stages.](figures/common-screen-pass-rates.png)

### V0

| Course method | Default | Reward tuning only | Tuned configuration | Change |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 4/4 | 4/4 | 4/4 | 0 |
| SARSA | 4/4 | 4/4 | 4/4 | 0 |
| DQN | 2/4 | 2/4 | 2/4 | 0 |
| REINFORCE | 4/4 | 4/4 | 4/4 | 0 |
| A2C-related Actor–Critic | 4/4 | 4/4 | 4/4 | 0 |
| PPO | 4/4 | 4/4 | 4/4 | 0 |

Q-learning, SARSA, REINFORCE, and Actor–Critic tied in all stages, matching the feasible routes from both alternate starts and averaging 7.00 ticks and 7.00 energy units. PPO also passed 4/4, averaging 10.00 ticks and 10.00 energy units. The reward search tested higher costs and retained the default reward. Q-learning and SARSA reused their respective default fits across all three stages, and the two companion methods retained 180 episodes. Only DQN changed learner settings, using exploration floor 0.10 and decay fraction 0.60. It passed one start per seed in both configurations and used more energy after tuning. The original study used Q-learning seed 7103 as its representative fit. It remains one of four equally ranked configurations after the extension.

### V1

| Course method | Default | Reward tuning only | Tuned configuration | Change |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 4/8 | 4/8 | 4/8 | 0 |
| SARSA | 2/8 | 2/8 | 2/8 | 0 |
| DQN | 0/8 | 0/8 | 0/8 | 0 |
| REINFORCE | 0/8 | 0/8 | 1/8 | +1 |
| A2C-related Actor–Critic | 0/8 | 0/8 | 0/8 | 0 |
| PPO | 4/8 | 4/8 | 4/8 | 0 |

Q-learning ranked first in all stages on ranking time and energy after tying PPO on passes. DQN used floor 0.20 and decay fraction 0.90. PPO doubled its budget to 360 episodes. Both tabular fits retained defaults. The companion methods selected 540 episodes each, with REINFORCE gaining one pass and Actor–Critic remaining at zero.

### V2

| Course method | Default | Reward tuning only | Tuned configuration | Change |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0/8 | 0/8 | 0/8 | 0 |
| SARSA | 0/8 | 0/8 | 0/8 | 0 |
| DQN | 0/8 | 0/8 | 0/8 | 0 |
| REINFORCE | 2/8 | 2/8 | 3/8 | +1 |
| A2C-related Actor–Critic | 1/8 | 1/8 | 0/8 | −1 |
| PPO | 0/8 | 0/8 | 0/8 | 0 |

DQN ranked first among the original four in all stages on fewer depletions, with no deliveries. Within that group, only SARSA changed learner settings, increasing its learning rate to 0.45. REINFORCE led the six-method ranking in all stages. The 540-episode budget raised its passes from two to three, while Actor–Critic’s passes fell from one to zero at the same budget.

### V3

| Course method | Default | Reward tuning only | Tuned configuration | Change |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0/8 | 0/8 | 0/8 | 0 |
| SARSA | 0/8 | 0/8 | 0/8 | 0 |
| DQN | 0/8 | 0/8 | 0/8 | 0 |
| REINFORCE | 0/8 | 0/8 | 1/8 | +1 |
| A2C-related Actor–Critic | 0/8 | 0/8 | 0/8 | 0 |
| PPO | 0/8 | 0/8 | 0/8 | 0 |

DQN led all six default and reward-only fits on fewer depletions. Among the original four, only DQN changed settings. It used floor 0.10 and decay fraction 0.60 and stayed ahead of PPO on energy at equal depletions and ranking time. Both companion methods used 360 episodes after budget selection. REINFORCE recorded the only V3 pass in the expanded screen. Its policy from training seed 7103 started with 48 charge units, picked up the refill at tick 29, packed it at tick 59, and staged it at tick 63. Actor–Critic remained at 0/8.

### V4

| Course method | Default | Reward tuning only | Tuned configuration | Change |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0/8 | 0/8 | 0/8 | 0 |
| SARSA | 0/8 | 0/8 | 0/8 | 0 |
| DQN | 0/8 | 0/8 | 0/8 | 0 |
| REINFORCE | 0/8 | 0/8 | 0/8 | 0 |
| A2C-related Actor–Critic | 0/8 | 0/8 | 0/8 | 0 |
| PPO | 0/8 | 0/8 | 0/8 | 0 |

DQN led each stage on fewer depletions. Its tuned option trained at low charge, and its confirmation depletion count rose from zero to three. Q-learning used learning rate 0.12 and floor 0.10, SARSA used learning rate 0.45, and PPO and Actor–Critic used 360 episodes. REINFORCE retained 180 episodes. No configuration completed a mission.

### V5

| Course method | Default | Reward tuning only | Tuned configuration | Change |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0/8 | 0/8 | 0/8 | 0 |
| SARSA | 0/8 | 0/8 | 0/8 | 0 |
| DQN | 0/8 | 0/8 | 0/8 | 0 |
| REINFORCE | 0/8 | 0/8 | 0/8 | 0 |
| A2C-related Actor–Critic | 0/8 | 0/8 | 0/8 | 0 |
| PPO | 0/8 | 0/8 | 1/8 | +1 |

DQN led the original four default on depletions and reward-only on energy after a tie on depletions. REINFORCE led the expanded default and reward-only stages because it staged one order in each, with zero passes. PPO led the expanded tuned stage on one pass at 540 episodes. Q-learning used learning rate 0.45 and floor 0.05, SARSA used 0.12 and 0.10, and DQN trained at low charge. REINFORCE retained 180 episodes and Actor–Critic selected 360.

### V6

| Course method | Default | Reward tuning only | Tuned configuration | Change |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0/8 | 0/8 | 0/8 | 0 |
| SARSA | 0/8 | 0/8 | 0/8 | 0 |
| DQN | 0/8 | 0/8 | 0/8 | 0 |
| REINFORCE | 0/8 | 0/8 | 0/8 | 0 |
| A2C-related Actor–Critic | 0/8 | 0/8 | 0/8 | 0 |
| PPO | 0/8 | 0/8 | 0/8 | 0 |

DQN led all three stages on fewer depletions. The tuned DQN used exploration floor 0.20 and decay fraction 0.90. Q-learning used learning rate 0.12 and exploration floor 0.10, SARSA used learning rate 0.45, and PPO used actor rate 0.008 with its default ten-episode rollout. REINFORCE selected 540 episodes and Actor–Critic retained 180.

### V7

| Course method | Default | Reward tuning only | Tuned configuration | Change |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0/8 | 0/8 | 0/8 | 0 |
| SARSA | 0/8 | 0/8 | 0/8 | 0 |
| DQN | 0/8 | 0/8 | 0/8 | 0 |
| REINFORCE | 0/8 | 0/8 | 0/8 | 0 |
| A2C-related Actor–Critic | 0/8 | 0/8 | 0/8 | 0 |
| PPO | 0/8 | 0/8 | 0/8 | 0 |

PPO led all three stages on fewer depletions, with zero staged orders. It used actor rate 0.004 and a five-episode rollout. Q-learning used learning rate 0.12 and exploration floor 0.10, DQN used floor 0.10 and decay fraction 0.60, and SARSA retained default settings. REINFORCE selected 540 shifts and Actor–Critic selected 360.

Only V0 cleared a full confirmation panel in the initial screen. The results from the original four-method screen guided the targeted experiments in Section 6.3.

## 6.3 Targeted follow-ups by phase

The targeted experiments start with V1 because V0 already met the pass criterion in the initial screen. The follow-ups used phase-specific training budgets, seeds, and test panels, so their pass counts are reported separately from the pooled counts in Section 6.2. The phase descriptions give the selected learner and training settings, and the table at the end of this section gives the reward coefficients. Appendix A identifies the archived run configurations for each comparison. [Follow-up data](evidence/2026-12-08-bmds2114-hint-free/derived/follow-up.csv)

### V1 — Item-aware pickup and delivery

At 180 episodes, Q-learning's development advantage narrowed to 4/8 on alternate starts. The larger retry reopened the comparison on new seeds and alternate starts. Doubling delivery credit or halving failure cost did not displace the original reward. Q-learning met all eight cases with the 480-episode default recipe at a mean 14.00 ticks and 13.20 energy units. SARSA improved by one pass after increasing its learning rate to 0.45. The 960-episode PPO retry stayed at two passes. A separate service-screen round found PPO at 8/8 on different seeds and cases with 960 episodes and zero milestone credits, averaging 15.00 ticks and 14.20 energy units. It establishes another viable V1 recipe. The final report selects Q-learning for clearing the matched 480-episode retry at the default reward and settings.

| V1 matched retry, fresh seeds 7203 and 7209 | Default | Reward tuning only | Tuned configuration |
| --- | ---: | ---: | ---: |
| Q-learning | 8/8 | 8/8 | 8/8 |
| SARSA | 4/8 | 4/8 | 5/8 |
| DQN | 0/8 | 0/8 | 0/8 |
| PPO | 2/8 | 2/8 | 2/8 |

### V2 — Charging before departure

The common screen and the early PPO charge tests showed that a larger reward and longer training could produce some high-charge passes while low-charge refill remained unresolved. The study moved to varied charge exposure and tested the resolution of the charge observation. An intermediate mixed-start round achieved 8/8 on development and 5/8 on shifted charges. The larger SARSA and Q-learning search crossed eight band widths and four learner settings. Development used seeds 6907 and 6911 and charges of 13, 18, 43, and 48 units.

The selected SARSA recipe used 2,900 episodes, varied starts, 4-unit charge bands, learning rate 0.25, discount 0.99, exploration floor 0.05, decay fraction 0.80, and zero initial action values. It used the V2 reward from the follow-up reward table throughout the targeted tuning. With fresh seeds 7901 and 7907, both items passed at charges 11, 17, 41, and 49, yielding 16/16 at mean 20.38 ticks and 17.48 energy units. The dashboard-style reproduction matched the 16/16 result and passed 8/8 on the second panel at 14 and 47 units, using the same two training seeds. Under the matched budget and varied starts, exact charge gave 1/16 and charge bands gave 16/16. The full-start exact-charge control also passed just 1/16. This is direct evidence for charge grouping within the selected representation and learner settings. The follow-up focused on two tabular methods and did not repeat the final charge-band search with every learner.

| V2 on the 16-trial charge panel | Default | Reward tuning only | Tuned with exact charge | Tuned with charge bands |
| --- | ---: | ---: | ---: | ---: |
| SARSA | 0/16 | 0/16 | 1/16 full starts and 1/16 varied starts | 16/16 varied starts |

### V3 — Pick, pack, and stage

The V3 operations comparison covered the original shortlist of Q-learning, SARSA, DQN, and PPO. It was complete before the companion screen recorded REINFORCE’s pass. The V3 evidence for REINFORCE and Actor–Critic therefore comes from the common screen in Section 6.2. Their performance with the longer training budget, revised rewards, and operations cases remains open.

The first 2,400-episode Q-learning confirmation passed 7/8, including a low-charge refill depletion as its one failure. The extension used 4,800 episodes per fit, development seeds 9263 and 9277, and five development charges. It raised delivery credit to 200, enabled pickup and packing credits of 30 and 60, and reduced the failure coefficient to 75. These service rewards credit progress through the sequence. Fresh seeds 9413 and 9421 faced both items at charges 11, 17, 41, and 49. The exact evaluation charge values were excluded from varied training.

| V3, 4,800 episodes, 16 fresh trials per row | Default | Reward tuning only | Tuned configuration | Tuned mean ranking ticks / energy |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | 0/16 | 2/16 | 13/16 | 39.31 / 24.20 |
| SARSA | 0/16 | 3/16 | **16/16** | **23.38 / 18.38** |
| DQN | 0/16 | 0/16 | 0/16 | 101.00 / 21.65 |
| PPO | 0/16 | **7/16** | **16/16** | 26.13 / 21.13 |

On the three locked learner records that share a simulator fingerprint, SARSA ranked first at default settings on fewer depletions, with zero passes. The separately exported DQN default recorded a lower depletion mean of 0.25 and also zero passes. It used the same budget, seeds, and cases under a different simulator fingerprint. That gives a direct case-panel comparison, with the software difference retained in Appendix A. PPO led the reward-only round. The tuned SARSA and PPO each passed 8/8 per seed. SARSA won the stated time and energy tie-breaks. Its recipe used 4-unit charge bands, varied starts, learning rate 0.20, discount 0.995, exploration floor 0.025, decay fraction 0.65, and zero initial action values. Q-learning used the same settings as tuned SARSA. PPO retained its packaged learner settings with varied starts and 6-unit charge bands. DQN used varied starts, exploration floor 0.02, and decay fraction 0.90. Its tuned fits recorded no depletions but still timed out, yielding no staged orders. The improvement after reward-only combines encoding and varied exposure, with additional learner setting changes for the tabular fits.

### V4 — Transfer across layouts

The first generated-floor screen selected compact PPO on parallel-aisle development. In the first offset cross-aisle panel, PPO passed 14/16, SARSA 7/16, and Q-learning 2/16. Each of their default and reward-only configurations passed 0/16. PPO's two tuned failures were low-charge refill cases that reached pickup and depleted before packing. A separate factored PPO fit also passed 14/16 on new seeds and charges. Extending training to 24,000 episodes with 75% low-charge starts yielded 10/16 with different seeds. Inspection found both early departures with insufficient charge and repeated charger waits. Additional experience alone had not resolved the failure pattern in those runs.

The next offset-floor follow-up passed 24/32, with seed 9547 missing all eight of its low-charge cases. The charging-credit search then rewarded additions above the previous charge peak to encourage useful top-ups. Recharging up to the previous peak earned zero credit. Two development recipes passed 32/32. Their mean completion times were 23.25 and 24.00 ticks, which gave the faster recipe priority. The selected policy encoded movement relative to the active service target and used factored PPO logits for navigation, battery context, and walls. It used 7-unit charge bands, generated offset-style training geometry, 75% low-charge training starts, discount 0.99, actor and critic rates 0.25 and 0.20, GAE 0.95, clipping 0.20, and four epochs. It trained for 16,000 episodes and used a layout development checkpoint. The follow-up reward table lists the V4 coefficients.

| V4 final PPO round, seeds 9577 and 9587 | Default | Reward tuning only | Tuned configuration |
| --- | ---: | ---: | ---: |
| PPO | 0/32 | 0/32 | **32/32** |

The final evaluation crossed two offset floors, both items, and charges 13, 19, 45, and 48. The training stream excluded the exact two floor geometries and these exact charges. Earlier policy and reward searches examined the same evaluation matrix. The final 32/32 therefore establishes fresh-training-seed replication on that matrix. Native Python averaged 26.44 ticks and 17.19 energy units. The later browser-runtime result matched 32/32 with different checkpoints and an average of 21.25 ticks and 16.25 energy units. The matched native controls show that the reward by itself did not produce a pass at the fixed budget. The final configuration bundles reward, representation, charge exposure, and checkpoint selection.

### V5 — Scripted traffic timing

The first traffic follow-up put Q-learning at 28/32 and SARSA at 27/32. A second reserved panel put Q-learning and SARSA at 31/32 and PPO at 30/32. Their four failures concentrated in carton at 18 charge units with replenishment release at tick 12. The subsequent round explored recharge credits with a compact encoding of scripted traffic position and interaction features. It checked two other release timings and varied charges. It used 11,000 episodes, varied starting charge, 6-unit bands, and the V5 reward from the follow-up reward table. The tabular recipes both used learning rate 0.20, discount 0.995, exploration floor 0.01, decay fraction 0.60, and zero initial values. PPO used its packaged learner settings.

| V5 traffic panel, seeds 9473 and 9479 | Default | Reward tuning only | Tuned configuration |
| --- | ---: | ---: | ---: |
| Q-learning | 0/32 | 2/32 | **32/32** |
| SARSA | 0/32 | 3/32 | 31/32 |
| PPO, separately fingerprinted run | 4/32 | 7/32 | 24/32 |

The Q-learning and SARSA rows share simulator fingerprint, cases, seeds, reward, and tabular settings within each comparable stage; their packaged defaults differ. SARSA led their reward-only comparison by one pass and had lower mean ranking time and energy when tuned. Q-learning's additional incident-free completion took priority. It averaged 29.91 ticks and 25.18 energy units, with four movement denials and zero stalls, depletions, or blocked moves. Both seeds passed all 16 cases. PPO logged more baseline and reward-only passes in the separately fingerprinted export on the same named panel. No DQN result was recorded for this final traffic panel. The winner is supported by the matching tabular comparison and the all-pass result, with the different PPO fingerprint and missing DQN coverage qualifying a broader ranking.

### V6 — Two learning AMRs

The common screen staged no orders and provided no passing coordination policy. The follow-up tested compact peer observations and credited each reward event to the robot that produced it, while the physical resolver continued to coordinate legal motion. An initial checkpoint comparison reached 13/16 for Q-learning and 11/16 for SARSA on the first reserved panel. The follow-up added a credit of 0.5 per unit restored, then tested fresh seeds on mixed starts. The two robots had independently varied initial charge in training and executed separate policies. The tested mixed charge pairs were 14/43 and 18/47 units in both orientations and under both item assignments.

| V6 mixed-charge replication, seeds 9449 and 9461 | Default | Reward tuning only | Tuned configuration |
| --- | ---: | ---: | ---: |
| Q-learning | 0/16 | 2/16 | **16/16** |
| SARSA | 0/16 | 1/16 | 12/16 |

Among the default fits, SARSA ranked first on fewer depletions at zero completions. Q-learning led reward-only and tuned. It trained for 12,000 episodes with 5-unit charge bands in the compact peer state, individual event rewards, development checkpoint selection, learning rate 0.18, discount 0.995, exploration floor 0.01, decay fraction 0.55, and zero initial values. SARSA used the same budget, observation and reward design, learning rate 0.25, discount 0.99, exploration floor 0.03, and decay fraction 0.65. Q-learning staged both orders in all 16 trials, averaging 38.88 ticks and 49.61 energy units with no recorded incidents or denials. SARSA averaged 1.75 staged orders and 12 passing trials. The comparison measures the complete recipes and reproducible modeled coordination between two learning robots under a shared resolver.

### V7 — Recurring fulfillment

The first common screen passed zero trials and staged zero orders for all four learners. Extended single-table SARSA showed four orders in some development shifts but did not qualify on confirmation. Individual event rewards, varied initial charge, and local peer context raised mean output to three orders in an exploratory follow-up, compared with 1.25 for its matched team-reward configuration. Neither passed. Recharge and multi-step experiments also fell short of acceptance.

The representation diagnostic summed action values from base, charge, peer, and joint components. Experiences at related charge and peer states could update shared components through the same TD error. A 10,000-shift factored SARSA study passed 6/8 on replication, while the matched single-table version passed 0/8. Both factored policies staged four orders per shift. One carton-first burst shift stalled and another depleted. The diagnostic held fixed the reward, exploratory settings, charge exposure, peer encoding, evaluation cases, and training seeds for the single-table comparison. The change in value representation provided the basis for advancing factored SARSA.

The next round trained for up to 12,000 shifts and retained learning rate 0.30, discount 0.995, exploration floor 0.01, decay fraction 0.50, zero initial values, and one-step updates. Each robot independently sampled starting charge from 22, 27, 32, 37, 42, 47, and 50 units. Confirmation used 50 units per robot. The follow-up reward table lists the V7 milestone and cost coefficients. Every 250 shifts from episode 6,000, the experiment evaluated the frozen policy on 12 development shifts, crossing workload, first item, and release offsets of 0, −2, and +2 after tick zero. Three development seeds passed 36/36 in total. Two alternatives also passed, and the chosen case had the shortest mean cycle time under the ranking. The confirmation fits at seeds 8423 and 8443 selected episodes 12,000 and 11,500 using the development schedules.

| V7 SARSA, matched replication panel | Passes | Orders staged in eight shifts | Mean energy per shift |
| --- | ---: | ---: | ---: |
| Default | 0/8 | 0 | 91.90 |
| Reward tuning only | 0/8 | 6 | 54.40 |
| Tuned single-table control | 0/8 | 16 | 84.85 |
| Factored with final training policy | 8/8 | 32 | 103.55 |
| Factored with selected development checkpoint | **8/8** | **32** | 103.70 |

The selected checkpoints and final-training policies both averaged four orders per shift on replication. The selected checkpoints reduced mean cycle time from 29.75 to 29.44 ticks while adding 0.15 energy units per shift. The selection ranking gives time priority over energy. The exact episode-12,000 policies coincide for seed 8423. The selected checkpoints also passed 8/8 on the early-release panel at a mean 31.34 cycle ticks and 103.20 energy units. Both panels recorded zero depletions, blocked moves, or stalls for the selected recipe, and one isolated denial per panel. These were two evaluation panels applied to the same two trained seeds.

### Follow-up reward profiles

V0 and V1 retained the default reward coefficients in Section 4.4. The table below gives the reward profiles for the later comparisons and selected configurations in V2–V7.

| Phase | Reward profile used for | Delivery / pickup / packing | Restored charge / new peak | Time / energy / blocked or denied / failure | Queue entry / return to charger |
| --- | --- | ---: | ---: | ---: | ---: |
| V2 | Selected SARSA configuration | 200 / 30 / 0 | 0 / 0 | 0.20 / 0.05 / 1 / 75 | — |
| V3 | Final multi-algorithm comparison | 200 / 30 / 60 | 0 / 0 | 0.20 / 0.05 / 1 / 75 | — |
| V4 | Selected factored PPO configuration | 200 / 30 / 60 | 0 / 2 | 0.75 / 0.15 / 1 / 150 | — |
| V5 and V6 | Final multi-algorithm comparisons | 200 / 30 / 60 | 0.5 / 0 | 0.50 / 0.05 / 1 / 100 | — |
| V7 | Selected factored SARSA configuration | 250 / 35 / 80 | 3 / 0 | 1 / 3 / 12 / 150 | 60 / 120 |

## 6.4 Robustness, efficiency, and scalability

The evidence tests shifts in starting charge, item assignment, floor layout, and traffic or release timing. V4 illustrates separate meanings of transfer and replication. Its final floors were new to the training policies while the experimenters had already used the case matrix to choose a reward. The V7 shifted releases test schedule sensitivity in an 80-tick horizon. Each replication near the original releases provides little information about substantially different demand processes, floor scales, or fleet sizes.

The study measured operational efficiency in simulation ticks and modeled energy. Training exposure is available as both episodes and ticks. A short mission can end sooner and use fewer interactions at the same nominal episode budget, so the experiments establish recipe-level outcomes at their stated exposure. Training time, inference latency, memory, and sample efficiency at a fixed interaction budget were outside the measured comparison. Tabular states are inspectable, and factored components permit reuse across similar conditions. Transfer and training cost at larger state scales remain empirical questions.

# 7. Results, Evaluation and Discussion

## 7.1 Selected policies and supporting evidence

The provisional leader is the learner chosen from the initial four-method development screen to test reward alternatives. The final selections draw on the later confirmation and follow-up results. Appendix A maps each selection to the archived run and trial records. [Evidence index](evidence/2026-12-08-bmds2114-hint-free/README.md)

| Phase | Provisional leader from the four-method development screen | Best-supported final configuration | Confirmation outcome | Selection rationale |
| --- | --- | --- | --- | --- |
| V0 | Q-learning, tied with SARSA | **Q-learning** representative, tied with **SARSA, REINFORCE, and Actor–Critic** | 4/4 each at 7.00 ticks and 7.00 energy units | Four-way tie on the complete ranking. Q-learning was retained as the representative fit from the original shortlist. |
| V1 | Q-learning | **Q-learning, packaged defaults at 480 episodes** | 8/8 at 14.00 ticks and 13.20 energy units | Cleared both items from both alternate starts per seed before any reward or learner-setting change. |
| V2 | PPO | **SARSA with varied starts and 4-unit charge bands** | 16/16 plus 8/8. The larger panel averaged 20.38 ticks and 17.48 energy units. | Grouped charge passed every case where exact-charge controls passed one case each. |
| V3 | PPO | **SARSA with service rewards and varied charge bands** | 16/16 at 23.38 ticks and 18.38 energy units | Tied tuned PPO on passes and used 2.75 fewer ticks and 2.75 fewer energy units on the same panel. |
| V4 | DQN | **Factored PPO with top-up reward and a layout checkpoint** | 32/32 at 26.44 ticks and 17.19 energy units natively | Replicated all passes on two floors excluded from training and four charge levels. |
| V5 | DQN | **Q-learning with compact traffic state and recharge credit** | 32/32 at 29.91 ticks and 25.18 energy units | Its all-pass result outranked the faster SARSA result with one failure. |
| V6 | DQN | **Q-learning with local event rewards and a fleet checkpoint** | 16/16 joint missions at 38.88 ticks and 49.61 energy units per mission | Staged both orders in every mixed-charge trial and recorded zero denials. |
| V7 | PPO | **Factored SARSA with a development checkpoint** | 16/16 across two panels with four orders staged per 80 ticks | Factoring raised completed work. Checkpoint selection slightly reduced cycle time at equal throughput on replication. |

All selected configurations were trained independently for their own phase. A later selection can therefore differ from the early provisional leader. The early leaders in V2–V7 were useful development comparisons even when their frozen policies staged no orders.

## 7.2 Research objectives

**Fixed-floor competence.** V0 identified four implementations tied on route success and efficiency. V1 showed that the default Q-learning recipe could distinguish item assignments and act from alternate starts with a larger budget. The result is sensitive to the set of starts and fits, as the first V1 screen passed only half the cases.

**Constraints and reliability.** Varied charge and grouped observations made the V2 and V3 results robust over the tested low- and high-charge cases. V3 showed a positive reward-only response for several methods, with PPO leading that stage. Tuned SARSA led on efficiency after both methods cleared the panel. V4 established transfer to two exact training-excluded geometries under a shared service workflow. V5 and V6 passed the tested traffic and two-robot checks, with substantial increases from the fixed-budget default and reward-only controls. The simultaneous changes in some later configurations support a policy selection while leaving individual contributions unresolved.

**Shift operation.** The final V7 policy and deterministic dispatch both managed four orders per shift, or 5.00 per 100 ticks. Both left two orders unfinished under paced demand and eight under burst demand. The matched comparison therefore demonstrates realized shift output and a capacity gap under burst load.

| V7 panel and controller | Passes / trials | Staged per shift | Mean cycle ticks | Mean packing queue ticks per shift |
| --- | ---: | ---: | ---: | ---: |
| Replication, releases +1 tick, selected SARSA | 8/8 | 4.00 | 29.44 | 7.13 |
| Replication, deterministic dispatch | 4/4 | 4.00 | 28.56 | 8.50 |
| Initial, releases −3 ticks, selected SARSA | 8/8 | 4.00 | 31.34 | 7.50 |
| Initial, deterministic dispatch | 3/4 | 4.00 | 30.00 | 8.50 |

The dispatch rows use each distinct schedule once, and each learned row applies the same schedules to two fits. Dispatch had shorter cycle times on both panels and recorded one depletion in the early-release carton-first paced case. SARSA had lower queue wait and zero depletions in the tested panels. Queue wait describes the part of a job spent in the packing queue, while cycle time includes the time from release through staging. The observed throughput was equal under each matched schedule.

## 7.3 Practical implications

The experiment can help prioritize which operating constraints deserve measurement. V2 and V3 show the value of inspecting departure charge alongside task progress. V4 highlights the need to evaluate a known workflow under changed station geometry. In V5, a movement denial can be a one-tick conflict that the resolver handles without a stall. In V7, a low packing-queue count can coexist with substantial unfinished demand. Operations would need assignment, service, and order-completion measures together to diagnose a capacity gap.

Facility use would require calibrated travel, service, charging, and demand data, plus independent verification of safe execution, monitoring, human oversight, and a fallback dispatch policy. The simulation results can guide those tests.

## 7.4 Limitations and threats to validity

- **Recipe and search effects.** The expanded baseline and reward-only comparisons paired all six methods on the same cases and budgets. Tuning used different search spaces, including budget only for the two added methods. Later searches further varied training exposure and representation. A chosen reward can favor learners whose state representation or exploratory behavior fits it. The final choices are the best-supported tested configurations under that search and ranking.
- **Small number of independent fits.** Many final panels apply several cases to just two fitted seeds. Both panels in V2 and V7 reuse those phase-specific fits. The all-pass counts describe observed coverage. They do not estimate a facility failure probability.
- **Scenario reuse and software differences.** V4’s offset cases were excluded from training and reused in reward development. V3’s separately exported DQN row and V5’s PPO row differ in simulator fingerprint from the other rows on their final panels. V4 showed runtime-dependent checkpoint choices even though both runtimes passed all cases. Appendix A records how the evidence was paired.
- **Algorithm and feature coverage.** The original screen benchmarks four methods, and the final operations studies have fewer fully matched comparisons in several phases. Site Actor–Critic and course A2C use related TD ideas with different update designs. Results from the site learner apply to that implementation.
- **Simulation scale and measurement.** Energy is synthetic, the layout is small, congestion follows modeled rules, and V7 stops at 80 ticks. The study covers two item types and at most two learning AMRs. Sustained operation, larger fleets, system resource cost, and physical safety require separate evidence.

# 8. Conclusion and Future Work

## 8.1 Conclusion

The hint-free study found a scratch-trained policy that met the acceptance criterion in each V0–V7 phase. Q-learning tied three other methods in basic navigation and led stocked-rack pickup. SARSA led the focused charging and packing comparisons, and factored PPO handled the tested offset-floor transfer. Q-learning passed the scripted-traffic and two-robot missions. Factored SARSA with development checkpoint selection sustained four staged orders in every tested V7 shift. Deterministic dispatch matched that output and completed its staged orders faster on average.

The most informative improvements were tied to identifiable failures. Charge bands addressed sparsely visited exact charge states. Floor-relative inputs and peak-charge credit addressed the transfer and charging diagnostics. Factored action values shared SARSA experience across recurring service and peer contexts. These interventions produced workable recipes under the tested simulation rules and provided concrete comparisons with the corresponding defaults.

## 8.2 Future work

1. Reserve new geometries and demand schedules before any tuning. Fit more independent seeds to measure transfer beyond the current case matrices.
2. Extend the matched six-method comparison to the final operating panels, holding interaction exposure and tuning effort constant. Compare a shared reward with independently tuned rewards to assess reward dependence.
3. Ablate the final refinements individually. V4 can separate the top-up coefficient from the representation and checkpoint. V5–V6 can separate local encoding, recharge credit, and training charge. V7 can test factoring under a longer shift and a broader arrival process.
4. Evaluate multi-hour synthetic workloads and larger fleets with dispatch, queue, and starvation metrics. Check whether backlog grows under sustained demand.
5. Calibrate with observed warehouse travel, charge, order, and station times, then validate the simulator and operating safeguards on separately collected data.

# References

- Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., & Kavukcuoglu, K. (2016). Asynchronous methods for deep reinforcement learning. *Proceedings of the 33rd International Conference on Machine Learning*, PMLR 48, 1928–1937.
- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature, 518*, 529–533. DOI 10.1038/nature14236.
- OpenAI. (2017). *OpenAI Baselines: ACKTR & A2C*. Synchronous advantage actor–critic implementation context.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms*. arXiv:1707.06347.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*, 279–292. DOI 10.1007/BF00992698.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning, 8*, 229–256. DOI 10.1007/BF00992696.
- Wurman, P. R., D’Andrea, R., & Mountz, M. (2008). Coordinating hundreds of cooperative, autonomous vehicles in warehouses. *AI Magazine, 29*(1), 9–19. DOI 10.1609/aimag.v29i1.2082.
- Warehouse RL Lab. (2026, December 8). *Hint-free warehouse simulation study* [Simulator source and generated trial records]. Appendix A identifies the commit, manifests, and run files.

# Appendices

## Appendix A — Run settings and provenance

The study ID is `2026-12-08-bmds2114-hint-free`. The evidence cutoff is **8 December 2026 at 22:11:14 SGT**, when the six-method extension finished. The evidence module contains the original files by run family, including fit configurations, seeds and policy hashes, episode logs, frozen trials, and original summaries. Use the file inventory to locate a filename inside its archive. Several V7 exports use per-seed manifests and trial files. The expanded `config_json` in each fit record supplies settings omitted from that family's manifest. The simulator source used for the runtime reference is commit `c3e3e61`. Earlier families retain their recorded source revisions and simulator fingerprints. [Evidence index](evidence/2026-12-08-bmds2114-hint-free/README.md) · [File inventory](evidence/2026-12-08-bmds2114-hint-free/file-inventory.csv) · [Study manifest](evidence/2026-12-08-bmds2114-hint-free/manifest.json)

| Phase | Primary evidence family in the study archive | Confirmation training seeds and panel | Simulator SHA-256 prefix in the recorded evidence |
| --- | --- | --- | --- |
| V0 | `bmds2114-scratch-screen-20261208-v0-v1` | 7103 and 7109 on `initial`, two starts each | `4bda75b1869f` |
| V1 | `bmds2114-scratch-retry-20261208-v1` | 7203 and 7209 on `replication`, two starts × two items each | `4bda75b1869f` |
| V2 | `bmds2114-varied-charge-20261208-v2` | 7901 and 7907 on `charging-validation` and `replication` | `614b3a7d3d0d` in the original manifest and `f2cd8acf8c78` in the deployed-runtime reproduction family |
| V3 | `bmds2114-v3-locked-operations-20261208` and `bmds2114-v3-dqn-{default,reward-only,tuned}-matched-operations-20261208` | 9413 and 9421 on `operations-confirmation`, both items × four charges each | `c33c5ab7820a` for the locked records and `93e70dace5d8` for DQN |
| V4 | `bmds2114-v4-ppo-offset-transfer-charging-20261208` | 9577 and 9587 on `offset-transfer`, two floors × both items × four charges each | `8e449a5c8dc0` |
| V5 | `bmds2114-v5-q_learning-traffic-validation-20261208`, with parallel `sarsa` and `ppo` exports | 9473 and 9479 on `traffic-validation`, two release ticks × both items × four charges each | `93e70dace5d8` for the tabular fits and `aa74ad5be991` for PPO |
| V6 | `bmds2114-v6-q_learning-operations-replication-20261208`, with a parallel `sarsa` export | 9449 and 9461 on `operations-replication`, two charge pairs × two assignments × two charge orientations each | `93e70dace5d8` |
| V7 | `bmds2114-v7-checkpoints-20261208` | 8423 and 8443 on `replication` and `initial`, two workloads × two first items per panel | `f2cd8acf8c78` in the selected-policy reproduction files |

**Common screen.** The six manifest stems are `bmds2114-scratch-screen-20261208-v0-v1`, `v2-v3`, `v4`, `v5`, `v6`, and `v7`, each appended to the same prefix. The manifests record development seeds 6101 and 6113, confirmation seeds 7103 and 7109, Python 3.13.9, a training budget of 180 per default fit, source revision `90ea89423511a6e9be28d713b4eae5aa0513087f`, and simulator fingerprint `4bda75b1869f…`. The V1 retry uses development seeds 6201 and 6213. The larger comparative checks use the distinct final family and panel listed in the table. Reconstruct stage-level reuse by matching `configuration` and `fit_id`.

**Six-method extension.** `bmds2114-saved-runs-course-extension-20261208` includes the manifest, fit configurations, training histories, trial rows, and summary for REINFORCE and Actor–Critic. It uses native CPython 3.13.9 on `90ea89423511a6e9be28d713b4eae5aa0513087f` and simulator fingerprint `4bda75b1869f…`. Its evaluation runner is from `5c861bb6b6685bf288ac20ccdcd79adcc4eb280d`. The manifest verifies one original fit at seed 7103 per phase by matching both policy hash and every confirmation trial in its panel, totaling 30 trials. The extension labels the selected budget stage `tuned_budget`. A tuned budget of 180 shares the reward-only configuration, and a retained default reward shares the baseline and reward-only configuration.

**Diagnostic references.** `bmds2114-service-screen-20261208-v1-*` contains the alternative V1 PPO and milestone-credit comparison. `bmds2114-charge-screen-20261208-v2-*` and `bmds2114-charge-bands-20261208-v2-*` contain preliminary charging diagnostics. `bmds2114-v4-ppo-offset-transfer-20261208-*`, `bmds2114-v5-locked-operations-20261208-*`, `bmds2114-v5-*-locked-replication-20261208-*`, and `bmds2114-v6-*-locked-checkpoint-20261208-*` contain earlier failed or near-passing trials. For V7, use `bmds2114-individual-rewards-20261208-v7-summary.csv` for the reward-allocation comparison, `bmds2114-factored-sarsa-20261208-v7-*` for the first factoring comparison, and `bmds2114-v7-checkpoints-20261208-matched-dispatch.csv` for the dispatch pairings.

**Runtime reproduction.** The V3–V6 parity package is `bmds2114-v3-v6-pyodide-8e449a5c8dc0-reproduction-summary.csv` and the accompanying `bmds2114-v[3456]-pyodide-8e449a5c8dc0-reproduce-seed-*.json` files. Native Python 3.13.9 reproduced all eight fitted policy hashes and 96 native evaluation records in dashboard-style batches. Pyodide 314.0.8 reproduced all 96 passes. V3 SARSA, V5 Q-learning, and V6 Q-learning matched native policy hashes and trial records. V4 PPO checkpoints for seeds 9577 and 9587 were 14,250 and 11,250 in Pyodide and 15,750 and 9,750 in native Python. A signed-in V4 seed-9577 run reproduced the browser checkpoint and 16/16 cases. Earlier Site v31 evidence records exact case reproduction of V2 seed 7901 on the varied-charge panel and V7 seed 8443 on the replication panel. Site v31 was deployed on 8 December 2026 at 18:43 SGT from site source `250fba52a035f675e8e6a9ab272d2f9331b3dec4`. These are runtime checks for identified runs.

## Appendix B — Measurement definitions and worked audit

| Field or statistic | Unit and audit rule |
| --- | --- |
| `phase`, `split`, `stage`, `algorithm`, `configuration`, `fit_id`, `seed` | Fit identity and comparison role. Training-seed counts describe independent fits. |
| `case`, `evaluation_seed`, `scenario_json` | Case identity and replay randomness. The standard evaluator uses `8201 + case_index + 101 × training_seed`. V7 checkpoint evaluations reuse the base case index across release offsets. |
| `passed`, `orders_completed` | One pass indicator and staged-order count per trial. Verify against completion and modeled incidents. Add across cases for the observed numerator. |
| `blocked`, `denials`, `stalls`, `depletions` | Distinct event or trial counts. Depletion counts robots in fleet results. Denials count resolver decisions and are reported even when the trial passes. |
| `steps`, `cost_ticks`, `mean_cycle_ticks`, `energy` | Elapsed ticks in realized results, ranking time, order release-to-stage cycle time, and modeled energy. The mean `cost_ticks` for unsuccessful missions includes the 101-tick ranking cost. |
| `pickup_tick`, `pack_tick`, `delivery_tick`, `charge_ticks` | Service milestones and charged wait ticks. In applicable missions, check pickup before packing and packing before staging. |
| `throughput`, `backlog`, `queue_wait_ticks` | Staged orders per 100 ticks, released orders still pending at tick 80, and total packing queue wait per shift. V7 uses backlog = released − staged. |
| `episodes`, `ticks`, `policy_sha256`, `checkpoint_episode` | Fit budget, interaction exposure, policy fingerprint, and selected training episode where supported. Use exact configuration and simulator provenance when reproducing the policy. |

**Worked V6 audit.** In seed 9449, on the carton-first case with AMR 1 starting at 43 units and AMR 2 at 14, AMR 2 staged at tick 16 and AMR 1 at tick 21. The mission took 21 ticks and 33.0 aggregate energy units. This row contributes one passing trial and two orders staged. Each of the two seeds contributed eight passing trials, giving 16/16 and 32 staged orders. Adding each robot’s completion as an independent pass would produce an incorrect denominator.

**Worked V7 audit.** A shift staging four orders in 80 ticks has throughput $4 \times 100 / 80 = 5.00$ orders per 100 ticks. With twelve burst releases, eight orders remain unfinished, regardless of whether the policy had a short queue wait. Count the resolver’s isolated denial separately from a stall.

## Appendix C — Case-level measurements

| Phase | Representative frozen case | Interpretation |
| --- | --- | --- |
| V0 | Seed 7103 Q-learning staged at tick 8 from B5 and tick 6 from C6. Seed 7109 and both SARSA fits did the same from those starts. | The phase mean of seven ticks aggregates two exact routes. |
| V1 | Seed 7203 Q-learning from B7 picked carton at tick 6 and staged at tick 15. From the same start, refill pickup occurred at tick 9 and staging at tick 13. | Different service paths both completed on the alternate start. |
| V2 | The two charge-banded SARSA fits each passed 8/8 on charges 11, 17, 41, and 49. Their respective means were 18.38 and 22.38 ticks. | Completing every case still left efficiency variation across fits. |
| V3 | At seed 9413, on refill at 11 units, SARSA charged for nine ticks and staged at 26. PPO charged for 13 ticks and staged at 30. | The pairing fixes training and evaluation seeds, floor, item, and starting charge. The four-tick difference coincides with the extra charger waits. |
| V4 | On the cross-aisle floor at 13 units, native seed 9577 PPO spent 15 ticks charging and staged carton at tick 30. At 45 units it charged zero ticks and staged at tick 15. | The two charge conditions changed the timing of the same workflow. |
| V5 | Q-learning seeds 9473 and 9479 each passed all 16 cases. Mean elapsed times were 28.88 and 30.94 ticks. | The earlier late-release concentration did not recur at the two timings in the final panel. |
| V6 | Q-learning seeds 9449 and 9461 passed 8/8 each, averaging 43.75 and 34.00 ticks respectively. | Each fit handled both charge orientations and both item assignments. |
| V7 | The replication burst carton case at seed 8423 staged four in 80 ticks, left eight pending, and recorded one denial and zero stalls. | The run passes despite a resolved denial and shows the burst service gap. |

The representative V3 pair uses case index 6 and evaluation seed 958920. The complete pair has both items at four charges for each trained policy. Appendix A points to the locked comparison and runtime check.

## Appendix D — Dashboard reproduction and interpretation

1. Open **Configure → Reproduce a study run**. Paste the appropriate per-seed JSON and load the study settings. For V0 and V1 use the effective seed-7103 or seed-7203 `config_json` from the respective fit CSV.
2. Train from scratch, then open **Study evaluation** and choose the panel named in Appendix A or the imported JSON. Use **Evaluate frozen policy**. Preserve the evaluation CSV beside the fit record.
3. Compare seed, simulator fingerprint, reward coefficients, usable checkpoint, and case fields before comparing scores. For V3–V6 use the Pyodide reproduction files for the browser runtime. For the V3 pair the matched PPO settings are in the locked run CSV. For V7 seed 8443 the replication reproduction file is `bmds2114-v7-checkpoints-20261208-reproduce-replication-seed-8443.json`.
4. Open the frozen case in replay or in Factory Studio when a runnable saved policy is available. Inspect the charger, service milestones, and movement decisions. The homepage reference animation is an illustration. A saved representative and the full trial panel serve different purposes.

## Appendix E — Historical pilots and submission material

The 1–4 December 2026 browser and packaged pilots are preserved under `docs/report/evidence/2026-12-01/` and `docs/report/evidence/2026-12-04/`. Their protocols included a V0 return leg and smaller batteries in later phases. The V2–V3 pilot used warm-up or policy transfer in selected arms. Historical DQN used route-derived guidance and progress shaping. V5's traffic ablation changed both feature inputs and the guide, and the V6 PPO replay-mode study varied frozen action selection. Their figures and performance tables concern their recorded releases. These pilots explain the development history and contribute no trials to the hint-free tables.

The course cover, group contribution record, and AI usage disclosure draw on the team's actual submission details. This Markdown contains the abstract, eight report sections, references, and research appendices.
