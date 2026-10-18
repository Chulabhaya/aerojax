# Prepared release retirement — owner approval required

This document prepares the requested retirement of the experimental GitHub
**release entries**. It performs no GitHub mutations. Do not execute the deletion
commands until the owner explicitly approves the final validated restoration.
Neither this PR nor CI changes visibility, merges branches, deletes releases or
tags, or rewrites history.

## Preserved references

| Reference | Commit | Purpose |
| --- | --- | --- |
| `v1.0.0` | `ac90f65e5ae9ddada1c85a17472a077c50744425` | Original MARS-paper release; retain unchanged |
| `experimental/v5` | `fd14d33449a0bb4019265fc254cb487f1a7582da` | Exact snapshot of v5 and the pre-restoration main branch |

The restoration PR is based on the existing main commit. Merging it normally
will preserve all v1–v5 ancestry. The experimental branch can continue development
without changing the maintained paper benchmark. Keep the historical v2–v5 tags
as reproducibility references even if their release entries are retired.

## Release inventory

Snapshot collected on 2026-10-18. Titles, descriptions, release IDs, publication
dates, exact tag commits, and the empty asset inventories are archived in
[`release-inventory.json`](release-inventory.json).

| Action after approval | Tag | Release ID |
| --- | --- | --- |
| Retain | `v1.0.0` | `281131074` |
| Remove release entry only | `v2.0.0` | `385138482` |
| Remove release entry only | `v3.0.0` | `388074016` |
| Remove release entry only | `v4.0.0` | `392639098` |
| Remove release entry only | `v5.0.0` | `404276092` |

## Execution sequence after explicit owner approval

1. Verify the AeroJAX and MAPX restoration PRs are approved and their current head
   commits have passing CI. Confirm that MAPX installs the reviewed AeroJAX revision.
2. Verify `experimental/v5` and every tag still resolve to the archived commits.
   Confirm no release assets or release descriptions have changed since the inventory;
   archive any changes before proceeding.
3. Merge the approved PRs using normal merge or squash operations. Do not reset or
   force-push main. Preserve `v1.0.0` and all experimental tags.
4. Delete only the four approved release records, using these exact IDs:

   ```sh
   gh api --method DELETE repos/Chulabhaya/aerojax/releases/385138482
   gh api --method DELETE repos/Chulabhaya/aerojax/releases/388074016
   gh api --method DELETE repos/Chulabhaya/aerojax/releases/392639098
   gh api --method DELETE repos/Chulabhaya/aerojax/releases/404276092
   ```

5. Check that the v1 release still exists, no tags changed, and the experimental
   branch still contains v5. Set the retained v1 entry as the latest release if
   GitHub does not select it automatically. Do not alter its tag or source commit.
6. Repository visibility remains a separate owner decision. Neither merge approval
   nor release retirement approval authorizes making either repository public.

Release deletion removes the GitHub entry and cannot restore its original ID if
recreated. The archived notes and retained tags preserve the source references.
