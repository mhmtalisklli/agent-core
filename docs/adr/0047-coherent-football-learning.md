# ADR 0047 — Coherent football learning and trial evidence

## Decision

Keep the football research workflow modular and compare a joint count challenger with the
reference model, the saved adaptive model and the rolling candidate. A protected local trial
contains restricted observations, fitted artifacts, shadow forecasts and their outcome records.
Promotion and the daily production forecast remain under the existing approval policy.

The redesign replaces independent aggregate count heads in the new challenger. It keeps the
canonical fixture ledger, factor registry, mathematical fitting library, execution worker,
scheduler and immutable forecast history. The previous StatPal count studies remain available
as separate experiments.

| Stage | Boundary | Decision |
| --- | --- | --- |
| Acquisition | Source terms and collections differ | Reuse the existing StatPal and PitchAPI jobs, financial ledgers and protected stores. |
| Reconciliation | Scores, seasons and vendor definitions may disagree | Require a unique canonical identity and the same regulation score for historical StatPal labels. Compare side-level counts in the fit partition before sharing a definition. Keep the remaining provider columns distinct. |
| Features | Event, publication, retrieval and use times differ | Resolve model inputs through provenance and effective times. Keep verified zero, missing and conflicted values distinct. Admit verified pre-match observations only if their retrieval precedes the forecast cutoff. |
| Training | Archives can describe old events collected recently | Separate chronological fit, model selection, calibration and a later historical test. Earlier completed events can reconstruct retrospective features for fit, selection and calibration. The historical test admits new StatPal feature values only if their effective timestamp precedes the cutoff. Never present reconstructed evidence as an original prospective observation. |
| Artifacts | Additional labels and live inputs have different effects | Maintain separate model arms and run the same enriched model with and without new inputs. Hash effective training inputs and labels. An unchanged dataset reuses the fitted weights. |
| Forecasting | Aggregate and team heads could contradict one another | Derive totals, halves, results and both-teams-to-score probabilities from the same samples. |
| Settlement | Repeated jobs, delayed details and result corrections can bias aggregates | Freeze the first pre-kickoff shadow record per fixture and model version for prospective scoring. Store later result versions separately. Evaluate all arms against the same observed values. |
| Learning | New batches and changed outcomes may be irrelevant to training | Use the existing readiness schedule to inspect new observations. Fit only when effective training inputs change. Keep prospective results separate from retrospective comparisons. |

## Statistical model

Fit regularized log-rate models for team goals, corners and shots, and for total cards and fouls.
Use an overdispersion estimate from the fit set to propose a negative-binomial alternative to the
Poisson model. Select with proper log loss on the selection set. Pool sparse competition rates
toward the global fit-set rate. A separate block calibrates parent rates. Fit conditional binomial
fractions with beta smoothing for first-half goals and shots on target. The remaining goals belong
to the second half. An observed regulation goal can occur without a corresponding shot on target
in some source definitions. Apply the shot subset constraint only to shots on target versus shots.

Conditional fractions enforce real count relations. The parent heads are sampled independently
conditional on their features. Shared tempo, player replacement effects, nonlinear interactions
and additional count families remain falsifiable experiments. Prospective performance is necessary
to assess improvements when saved historical baselines may have seen part of the replay period.

## Operations

Run the challenger from `football_advanced_readiness` during the licensed research window. It
records shadow forecasts before kickoff and settles them after eligible outcomes arrive. The
versioned summary retains calibration, Brier score, log loss, CRPS, absolute error and bias by
target and competition. Compare aggregate performance on identical fixture and target populations.
Training and forecasts derived from trial-only sources remain subject to the recorded expiry
and the existing StatPal expiry operation. The protected pipeline accepts no external inference
requests. Ordinary model routing remains `FREE_ONLY`.
