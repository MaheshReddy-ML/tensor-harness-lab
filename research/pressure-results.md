# Context search changed inputs but did not pass screening

**Keep the lexical parent.** The earlier pilot had no final input changes
on test. This time 35 of 72 matched test comparisons changed the final
prompt. Development-guided search and matched random search still rejected
all nine proposals apiece. Both stopped at the three-round plateau on each
seed. No weight, default, search rule or approval changed.

[Protocol](pressure-protocol.md) · [Lock](pressure-lock.json) ·
[Paired results, costs and reasons](pressure-results.json) ·
[Offline audit](audit_pressure.py)

Commit `27c0673` froze the controller identity, three plans, data hashes and
probe stop rule before decoding. The coding assistant prepared and ran this
local Qwen3-1.7B MLX 4-bit comparison. All 156 questions and 420 passages
were distinct. These filtered SQuAD and HotpotQA subsets use the upstream
labels with programmatic checks. They received no new human adjudication.
The controls had eight development questions per seed. Each verified one
on every seed. The probe used 48 calls and 11,687 tokens before search.

| Seed | Changed inputs with lexical caps 16 / 32 / 48 | FIFO caps 16 / 32 / 48 | Settings changing ≥2 of 8 |
|---:|---|---|---:|
| 101 | 2 / 3 / 3 | 2 / 1 / 1 | 4 |
| 211 | 4 / 3 / 0 | 4 / 3 / 0 | 4 |
| 307 | 6 / 4 / 2 | 6 / 3 / 1 | 5 |

## Generation log

Every score gives exact / verified out of eight on a fresh validation
block. Each block contains four single-source and four two-source cases.
Both strategies saw the same paired cases. An identical trial within a
block shares one measurement.

| Seed | Round | FIFO | Lexical | Guided | Score | Random | Score |
|---:|---:|---:|---:|---|---:|---|---:|
| 101 | 1 | 4/4 | 4/4 | lexical-32 | 4/4 | fifo-32 | 4/4 |
| 101 | 2 | 0/0 | 0/0 | fifo-32 | 0/0 | lexical-32 | 0/0 |
| 101 | 3 | 2/2 | 2/2 | lexical-16 | 3/2 | lexical-48 | 4/3 |
| 211 | 1 | 2/1 | 3/2 | lexical-32 | 4/3 | fifo-32 | 3/2 |
| 211 | 2 | 1/0 | 1/0 | lexical-48 | 1/0 | lexical-48 | 1/0 |
| 211 | 3 | 2/1 | 2/0 | fifo-32 | 2/1 | lexical-32 | 2/0 |
| 307 | 1 | 3/3 | 3/3 | lexical-32 | 4/3 | fifo-48 | 3/3 |
| 307 | 2 | 1/0 | 1/0 | fifo-32 | 2/0 | fifo-32 | 2/0 |
| 307 | 3 | 1/1 | 1/1 | lexical-16 | 1/1 | lexical-48 | 1/1 |

Across 72 validation questions the guided trials verified 14, the random
trials 13, and each fixed control 12. All 18 trials missed at least one
required verified gain. Two per strategy lost a verified answer somewhere
in screening. Four guided and three random trials introduced an invalid
response. On seed 211, for example, the first guided proposal gained one
verified validation answer against lexical but lost its only verified
development answer. Each measured policy preserved the same nine of 24
unrelated successes. The low-pressure regression prompts never changed.

## Sealed diagnostics

Neither strategy inherited a proposal. Both selected lexical-0 for all
seeds. Test compared their last rejected settings for diagnosis only.
The last column counts inputs changed versus each trial's own retention
rule without compaction. Each comparison has 12 cases.

| Seed | FIFO | Lexical | Guided last trial | Score | Random last trial | Score | Changed guided / random |
|---:|---:|---:|---|---:|---|---:|---:|
| 101 | 3/2 | 4/3 | lexical-16 | 4/3 | lexical-48 | 5/3 | 10 / 4 |
| 211 | 1/1 | 1/1 | fifo-32 | 2/2 | lexical-32 | 2/2 | 4 / 6 |
| 307 | 3/2 | 4/2 | lexical-16 | 5/3 | lexical-48 | 4/2 | 8 / 3 |

The diagnostic guided settings verified eight of 36, random seven and
lexical six. Relative to random, guided gained one verified answer and
lost none on seed 307. All other families tied. The two-sided family sign
p-value was 1 on each seed. Neither the eight-case validation blocks nor the
12-case tests can meet the 32-case confirmation minimum. The small difference
cannot establish a search advantage. The seeds also varied the material,
so seed effects cannot be isolated from task difficulty.

| Seed | Calls including warm-up | Tokens | Elapsed seconds |
|---:|---:|---:|---:|
| 101 | 241 | 54,023 | 70.73 |
| 211 | 217 | 49,763 | 56.73 |
| 307 | 249 | 55,246 | 59.15 |

Search used 707 calls and 159,032 tokens, separate from the development
probes. Peak allocation during measured episodes was 1.19 GiB. Prompt
reconstruction used the same tokenizer without further generations.
The original journals and a second offline export matched the aggregates.
Keep these questions out of future tuning. Before considering Phase B,
obtain independent review and show preserved gains on new families.
