# TASK-022 operational recovery and measured learning

On December 10 the worker began the research node at 08:03:08 Istanbul time. The Mac recorded
sleep at 08:03:11 and a maintenance wake at 08:19:44. The node completed with 5.182 seconds of
measured execution. The scheduler's old submission-based wall deadline requested cancellation
before the verification node could run. Sleep accounted for the large divergence between the
persisted timestamps and the node duration.

The existing PostgreSQL worker now has two bounded scheduling lanes. The critical lane serves
preparation, daily research and settlement, while acquisition and training use the standard
lane. Scheduled queue limits use wall time and apply only while the run remains queued. The
worker starts the execution budget with its monotonic clock. A checkpoint yield keeps the
original run and completed steps. A valid terminal result remains available after a sleep or
an execution slice is exhausted. The platform records distinct overdue, missed and cancelled
events. A lightweight check verifies that the current daily forecast has an independent audit.
Recovery takes only future kickoffs and writes its actual cutoff.

Historical recovery validates the archived fixture identity and timestamps against canonical
point-in-time evidence and the interrupted run's durable research attempt. It adds separate
settlement records and error research tasks with a manifest and immutable source fingerprint.
It does not create a production audit or replace a forecast. Later provider observations can
settle previously unresolved categories through the existing acquisition path.

Daily scorecards measure numerical error, signed bias, strict expected-value exceedance,
fixed pre-match threshold decisions and probability calibration independently. The category
table retains prior-period and exact paired reference metrics. Match reports use the original
predictions and can be obtained through the existing report command.

The approved teacher program uses the existing isolated OpenRouter adapter and ledger. It
takes local owner approval for a specific evidence package, pinned endpoint prices and distinct
task reservations. The operational route remains FREE_ONLY. The model changes tested here are
an exponential tilt of the original joint score distribution, Beta-Binomial dispersion for
shots on target conditional on shots, and a fixed thinning control. Original goal and shot
parent draws are preserved in the conversion test.

The calibration candidate trains only on independently verified results already available at
the cutoff, deduplicates unchanged observations and captures a separate pre-match shadow.
The fixed calendar diagnostic and the prospective record remain distinct. Prospective
settlement links the shadow to the independently reconciled outcome of the original forecast.
The two conversion candidates use the existing restricted unified study, versioned training
signature and expiry. Their prospective results are scored separately against the joint arm.
Both sets of candidates require fresh paired evidence and owner approval to enter production.

The football fixture list reads the earliest verified pre-kickoff prediction for the current
kickoff, including records supported by an explicit historical recovery manifest. It pairs that
snapshot with verified regulation and halftime scores and reviewed count statistics. Positive
event realization, expected-count exceedance and the correctness of the most likely direction
are separate measures. Other versions, full distributions and evidence remain in the details.
