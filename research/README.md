# Research evidence

**Teacher-Guided Context Optimization for Small Language Models: A Controlled Study of Weight-Space Programming and Harness Efficiency**, Mahesh (2026). The local IEEE-format publication package is a separate deliverable. The repository provides citation metadata and aggregate evidence.

| Artifact | Contents |
| --- | --- |
| [Protocol](PROTOCOL.md) | Locked design and endpoints |
| [Results CSV](results.csv) | 192 arm/model/budget or task-family aggregates |
| [Results JSON](results.json) | Case-clustered confidence intervals, component contrasts and frontiers |
| [Runtime amendment](RUNTIME_AMENDMENT.md) | 1.7B Metal recovery and timing caveats |
| [Late-query check](LATE_QUERY.md) | Secondary delayed-query evaluation |
| [Published numbers](../docs/harness_generalization.md) | Interpretation, including the ablation and accuracy regression |

`python research/audit_locked_results.py research` validates the aggregate counts, efficiency ratios and paired intervals used in the paper. With Matplotlib installed, `python research/plot_publication.py` redraws the three publication figures from the same aggregates. The separate research archive is required for regenerating item-level results. No raw datasets, item traces, unpublished manuscript, or model snapshots are distributed here.

The SDK tests validate software behavior. They do not supply new empirical evidence of WSP or harness efficacy.

## Follow-up comparisons

The [passage window](window-results.md), [citation renderer](citation-results.md) and [short answer instruction](shape-results.md) studies have their own locks and outcomes. The instruction study rejected a candidate that lost protected answers despite higher confirmation accuracy. These follow-ups leave the original paper aggregates intact.

The [independent evidence replication](independent-results.md) compares the same three prompts on SQuAD, HotpotQA and GSM8K subsets using two model snapshots. The [protocol](independent-protocol.md) links source revisions, selection code, paired checks and private capture requirements. Both prompt changes lost protected answers. The existing behavior stays in place.

## Frozen-weight recursive experiments

The [Phase A protocol](rsi-protocol.md) and [generation log](rsi-results.md)
cover three seeded comparisons of development-guided and random search. All
18 trial proposals failed screening. The [input audit](rsi-prompt-changes.json)
found that compaction left all 72 diagnostic test prompts unchanged relative
to their matching uncompressed controls. Run `python research/audit_rsi.py`
to check the new aggregates independently of the original paper audit.
