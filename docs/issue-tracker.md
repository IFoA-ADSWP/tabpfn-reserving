# Issue Tracker — GitHub

Repo: `IFoA-ADSWP/tabpfn-reserving`
Configured by `/setup-matt-pocock-skills`.

## Vocabulary (triage labels)

Canonical role -> label string used here:
- bug -> `bug`
- enhancement -> `enhancement`
- needs-triage -> `needs-triage`
- needs-info -> `needs-info`
- ready-to-build -> `ready-to-build`
- needs-decision -> `needs-decision`
- wontfix -> `wontfix`

Exactly one category label (`bug`/`enhancement`) and one state label on every triaged issue.

**The two state labels were renamed 2026-11-11.** They were `ready-for-agent` and
`ready-for-human`, which named the *executor* — a distinction only the workflow cares
about — on a tracker that contributors, reviewers and external stakeholders also read,
where the first read as an internal instruction leaked into a public place. The pair now
describes the issue's state: `ready-to-build` means fully specified and unblocked, so
start now; `needs-decision` means a maintainer must choose or sign off first. The labels
were renamed in place on 2026-11-14, so existing issues kept their state.

## External PR rule

`external` = pull request whose author is NOT `IFoA-ADSWP` (the repo owner). Internal PRs are out of scope for triage discovery. An explicitly named PR is always triaged regardless of author.

## Operations

gh exposes these as first-class commands:
- View issue: `gh issue view N -R IFoA-ADSWP/tabpfn-reserving --json number,title,body,comments,labels,state`
- Create issue: `gh issue create -R IFoA-ADSWP/tabpfn-reserving --title ... --body ... --label ...`
- Comment: `gh issue comment N -R IFoA-ADSWP/tabpfn-reserving --body ...`
- Close: `gh issue close N -R IFoA-ADSWP/tabpfn-reserving` / reopen: `gh issue reopen N -R IFoA-ADSWP/tabpfn-reserving`
- List by label: `gh issue list -R IFoA-ADSWP/tabpfn-reserving --label <label> ...`

Sub-issues and blocking relationships have **no** `gh` subcommand (`gh` 2.101); use `gh api`:
- List sub-issues of #N:
  `gh api repos/IFoA-ADSWP/tabpfn-reserving/issues/N/sub_issues`
- Resolve the database id of any issue: `gh issue view N -R IFoA-ADSWP/tabpfn-reserving --json id -q .id` (a large
  number, NOT the issue #N). All write calls below take this database id.
- Add a sub-issue:
  `gh api repos/IFoA-ADSWP/tabpfn-reserving/issues/N/sub_issues -X POST -F sub_issue_id=<child-db-id>`
- List what blocks #N: `gh api repos/IFoA-ADSWP/tabpfn-reserving/issues/N/dependencies/blocked_by`
- List what #N blocks: `gh api repos/IFoA-ADSWP/tabpfn-reserving/issues/N/dependencies/blocking`
- Add a blocker:
  `gh api repos/IFoA-ADSWP/tabpfn-reserving/issues/N/dependencies/blocked_by -X POST -F issue_id=<blocker-db-id>`
- Remove a blocker:
  `gh api repos/IFoA-ADSWP/tabpfn-reserving/issues/N/dependencies/blocked_by/<blocker-db-id> -X DELETE`

If a call returns a 404, the endpoints may have moved; inspect with
`gh api repos/IFoA-ADSWP/tabpfn-reserving/issues/N --include` and retry against the path the response
nominates. Sub-issue/blocking ids are the child issue's numeric id, not its `#`-number's URL
form.

Issue reference resolution: bare `#N` resolves against `IFoA-ADSWP/tabpfn-reserving` by default.

## Wayfinding operations

- The map is one issue labelled `wayfinder:map`; its tickets are its sub-issues.
- Ticket labels: exactly one `wayfinder:research|prototype|grilling|task`, plus `wayfinder:map`
  on the parent. Wayfinder issues never carry triage labels.
- Child→parent link comes from the sub-issue relationship (not a body field).
- Frontier query (open, unblocked, unclaimed children): open sub-issues of the map whose
  `dependencies/blocked_by` is empty and which have no assignee. An unclaimed ticket is an
  open sub-issue with no assignee.
- Blocking uses the native GH dependency relationship only (see operations above).

## Tracker provenance

Run `gh --version` and record it here on setup:
- gh version: 2.101.0 (2026-09-15)

External-PR rule repeated for triage: external = author != owner.

## Local vocabulary

The canonical roles above are the **only** state labels the skills route on:
`needs-triage`, `needs-info`, `ready-to-build`, `needs-decision`, `wontfix`.
This repo also uses the labels below. They annotate or classify work; none of
them substitutes for a state label.

**Rule.** An issue that could be picked up carries **exactly one** canonical
state label, plus any number of the labels below. Every one of this repo's nine
open issues carried only the labels below on 2026-10-31, which makes the whole
repo invisible to `implement` — apply a state label whenever you touch one.

### Work type

| Label | Means |
| --- | --- |
| `experiment` | An investigation whose answer is a finding, not a diff (#11, #17, #18, #23). Close it with the finding recorded, not with merged code. |
| `redesign` | The existing approach has to be replaced rather than patched (#15). |

### Priority and audience

| Label | Means |
| --- | --- |
| `submission-blocker` | Must land before the hackathon submission (#1, #27). |
| `judge-facing` | Visible to the judges (#27). |

### State alias — replace, do not add

| Label | Becomes |
| --- | --- |
| `human-only` | Apply `needs-decision`. This label does not route; on its own the issue is invisible (#1). |
