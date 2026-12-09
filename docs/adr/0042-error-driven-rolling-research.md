# ADR 0042 — Learning from settled football forecasts

Accepted for implementation under TASK-018. Candidate promotion requires a separate review.

The settlement transaction records each verified original forecast, its actual result, the signed
errors and the original model inputs. A separate research task per statistical family retains
the link to the evaluated snapshot and the delivery receipt when available. Changed observations
append a new settlement revision. Matching deliveries and verified outcomes receive priority.
Statistical experiments reuse a signature over the relevant historical labels, dated inputs,
competition, test method and target definition.

Compare count models in successive chronological folds. Each fold fits on earlier matches,
selects on a later development slice and reports scores on the next slice. The experiment
distinguishes individual fixture error, recurring direction of error and evidence across
seasons. Shot-map agreement with PitchAPI team statistics establishes same-source consistency.
A separate compatible source is required for independent corroboration. Unavailable sources,
ambiguous regulation counts and sparse outcomes keep an explicit evidence status.

The rolling package reserves disjoint match dates for fitting, selection, calibration and archival
comparison. Dates leave the comparison window as subsequent verified results arrive. Audited
prospective fixtures enter fitting eligibility after settlement and chronological maturation.
Metadata identifies the actual fit rows, not the entire archive. Archival features are reconstructed
from earlier football events. Prospective evidence additionally requires every feature observation
to have been available at the recorded cutoff. Score comparisons label any exposure by the incumbent
separately. Population changes in labels or tested factor definitions can create a candidate.
The last audited adaptive model remains preferred pending review of independent evidence.
The rolling candidate is saved beside the preferred model in new pre-kickoff snapshots. Settlement
tracks the two models against the same verified outcomes and leaves previous snapshots intact.

PitchAPI acquisition refreshes due finished-fixture scopes with the existing free ledger before
bulk historical work. A cooldown avoids duplicate calls. Every dispatched HTTP attempt is counted
and its failure category is retained.
