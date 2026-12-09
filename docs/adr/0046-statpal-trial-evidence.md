# ADR 0046 — StatPal trial evidence and acquisition

## Admission

The StatPal credential has an independent protected local profile. The official API uses a query
credential. The client sends it to the fixed TLS host, performs no redirects, and records only
the operation, status, transfer size and timing. It strips the key echoed by the usage endpoint.
The dry discovery path reads responses in memory and stores only limited coverage and
reconciliation measurements.

StatPal advertises a 14-day trial, 300,000 requests per day and 12 GB/day for Total Sports Access.
The authenticated counter returns a request count and a day. It provides no plan, expiry,
bandwidth or renewal metadata. The published terms require written permission for systematic
collection into a database. The tutorial illustrates local storage. It does not establish this
account's retention or model training rights. The owner is handling the written clarification.

The acquisition lane needs a key-bound, protected local record of verified account evidence.
It checks the acquisition window, quota accounting, charging authorization, automated collection,
storage and retention before dispatch. A separate local owner authorization can permit potential
charges on the existing StatPal data requests, bounded by the local cutoff and local quotas. Free
eligibility remains a separate field. The final 15 minutes are reserved for shutdown and already
dispatched work.
The application does not renew, cancel, or change a StatPal subscription. StatPal's published
trial terms describe automatic charging unless the account holder cancels in time.

Sources: [StatPal pricing](https://statpal.io/#pricing),
[Terms of Service](https://statpal.io/tos/),
[Quick Start](https://statpal.io/quick-start-tutorial/),
[Official OpenAPI](https://statpal.io/static/openapi/openapi-compiled.yaml).

## Operational flow

- The official schema documents 22 V2 and 10 V1 soccer operations. Use V2 for primary league
  and season acquisition and V1 for compatibility checks. The operations include fixtures, dates,
  detailed statistics, player and coach profiles, team and league statistics, standings,
  availability, head-to-head, lineups, weather, editorial content, images and provider predictions.
  The operational lane collects the relevant football evidence. It does not call the odds or
  prediction endpoints.
- Work uses documented league and season or league and date batches. The official historical
  endpoints have no cursor or offset parameter. The daily fixture endpoint separately supports
  an offset. A current league season uses the endpoint's default because the explicit current
  season argument failed on the first Champions League sample.
- Work is checkpointed by scope and source parameters. Completed historical requests are reused.
  Current fixtures, availability and match previews refresh at bounded intervals. The pipeline
  prioritizes recent completed match detail and upcoming fixture evidence.
- Every dispatch reserves one request and a bounded response transfer before contact. The
  receipt settles actual compressed response bytes, including errors. Crashed reservations remain
  provisioned for that quota day. New batches compare local request counts with the account's
  reported usage date and count. The API does not expose transfer already used by other clients.
  Each client takes one ledger connection at a time while API downloads run concurrently.
- The StatPal workflow runs on the existing scheduler only once verified account metadata is
  recorded. Discovery can run independently. Acquisition takes a bounded slice of queued work
  and respects the morning forecasting window. The Master Agent receives deduplicated expiry
  events at the 72, 48 and 24 hour thresholds. A host outage can delay delivery.
- Licensed material stays in a separate PostgreSQL table. The expiry function removes only
  StatPal rows with an elapsed, explicitly recorded retention limit. The worker cannot directly
  delete observations or modify the canonical fixture ledger. Existing backups, if subject to
  a provider deletion requirement, must be handled according to the written agreement.

## Evidence use

Keep provider timestamps, local retrieval and the effective information cutoff distinct. A
provider feed update does not certify the publication time of an individual fact. Post-match
statistics are outcomes. Current player availability and historical injury dates are not proof
that those reports were known before a past kickoff. Quoted and editorial content remains
provider interpretation. Projected lineups and weather are estimates. Confirmed lineups may enter
local specialist context when both starting elevens are verified, the retrieval predates kickoff,
and ongoing use of derived features is permitted. The context stores counts and formations
without athlete names. It does not change model weights.

Identity uses a provisioned league, oriented club names and a date, with one unique canonical
candidate. Non-comparable regulation scores and conflicting identities are retained separately.
Upstream independence requires separate evidence. No automatic training or promotion follows a
source observation.

## Live validation on 2026-12-09

The official league and season catalogs resolved all ten configured competitions. Three
fixture requests per competition returned actual records for the current season, the previous
season and the provider's earliest listed match season. In nine competitions that earliest
sample was 2004/05. Eredivisie returned 2005/06. The full catalog is an indication of availability.
The sample is not a completed backfill.

All nine December 8 UEFA Champions League records matched canonical fixtures after review of
two source-specific club spellings. StatPal and PitchAPI agreed on total shots in eight of nine,
shots on target in eight of nine, and corners in nine of nine. Two of eight comparable yellow-card
counts differed. The original shot forecasts averaged 6.964 fewer shots than StatPal observed and
6.853 fewer than PitchAPI observed on the same fixtures. This checks the source definition
explanation in one measured cohort. The upstream providers' independence remains unverified.

The availability feed listed nine target competitions. Seven had nonempty missed or questionable
player reports in the sample. Empty lists and missing competitions were kept distinct from
verified player availability. The Champions League post-match feed contained events, player
statistics, formations and referee fields in the nine-match sample.
One upcoming Champions League fixture returned lineup and storyline payloads. The weather
endpoint answered, but the probe did not verify usable weather measurements. A sampled club profile
listed 34 squad entries and a transfer section. Its player and coach examples returned historical
sidelined intervals, player-season statistics and coach career history.

No licensed match archive or model training was started. Once the account terms arrive, stage
the verified fields in a JSON file with mode 0600. Supply the exact offset-aware expiry, the quota
timezone and limits, the charging and renewal status, and the written collection, storage,
retention, training and continued use permissions. Store a support reference without email
addresses or credentials. The local CLI binds the evidence to the protected credential.

```sh
.venv/bin/python -m agentcore.local.cli football statpal record-trial /absolute/path/verified-terms.json
.venv/bin/python -m agentcore.local.cli football statpal status
```

Set `training_existing_archive` when the recorded training authorization explicitly includes
observations already retained under the active trial. This opt-in requires `training` and trial-only
raw retention. The scheduled experiment groups previous and newly acquired trial batches after
verifying canonical regulation results. The acquisition-time permission flags remain intact.
The opt-in leaves the acquisition deadline, quota and production promotion rules in place.
