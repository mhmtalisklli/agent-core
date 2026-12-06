# Master Agent command reference

The mock channel supplies authenticated provider identity metadata. A locally provisioned
private sender/recipient pair maps to one canonical operator and one conversation.
The Master Agent answers in Turkish. It authorizes each operation independently of that binding.

| Command | Capability | Behavior |
|---|---|---|
| `/start` | Authenticated | Show canonical operator display name and granted capabilities. |
| `/help` | Authenticated | List commands available to that operator. |
| `/status` | `status` | Probe the application database and report the execution worker readiness supplied by the host. |
| `/agents` | `agents` | Show registered agent identifiers, versions and activation states. |
| `/workflows` | `runs` | List active workflow versions in the operator's allowlist. |
| `/tasks` | `runs` | Show up to 20 of the operator's recently updated runs, including active runs. |
| `/task <run-id>` | `runs` | Show the operator's verified state, stored result and error code, when available. |
| `/run <workflow-id> <JSON object>` | `submit` | Validate against the workflow's input contract and submit the latest active version of an allowlisted workflow. |
| `/cancel <run-id>` | `cancel` | Cancel an owned queued/waiting run or request cooperative cancellation of an owned running workflow. |
| `/approvals` | `approvals` | List up to 20 pending approval requests for owned runs. |
| `/approve <approval-id>` | `decide` | Approve an owned request through the existing approval service. |
| `/reject <approval-id>` | `decide` | Reject an owned request through the same service. |
| `/errors` | `runs` | List recent failed owned runs with their recorded error codes. |
| `/cost` | `usage` | Aggregate up to 100 recent owned records and identify fields with unknown values. |
| `/notifications [LOW\|NORMAL\|HIGH\|CRITICAL]` | `notifications` | Show or set the minimum proactive notification priority. Direct command replies remain independent. |

Examples:

```text
/run deterministic {"values":[1,2,4]}
/run approval {"values":[1,2,4]}
/notifications HIGH
```

Run and approval IDs are UUIDs. Spaces separate the command, workflow ID and JSON object.
Malformed commands return fixed Turkish guidance. Free-form text returns an explanation that
natural-language reasoning is unavailable. Run outputs can be shortened to fit the current
message limit. Artifact references carry scoped metadata; this version does not fetch files.

The Telegram transport also exposes `/report <run-id>` with the `runs` capability.
It generates a bounded text attachment from a successful run owned by the requesting operator.
Source file paths and arbitrary file names are not accepted.
