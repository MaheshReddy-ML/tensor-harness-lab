# When a shorter passage changes the final input

Four settings changed all 12 crowded prompts. Two changed none. No setting
changed the 12 short lookups. The zero-generation check and the input check
with both controls enabled agreed on all 144 candidate comparisons.
[Protocol](probe-protocol.md) · [Aggregate JSON](probe-results.json) ·
[Reproduction](../docs/rsi.md#check-development-inputs-before-search)

The local Qwen3-1.7B MLX 4-bit run used the frozen context-v1 policies in
`88494b8`. Compare each setting with its own uncompressed retention control.
A gain here means that all literal support excerpts survived where at least
one was previously absent.

| Retention | Cap | Changed inputs / 24 | Support gained | Support lost |
|---|---:|---:|---:|---:|
| FIFO | 16 | 12 | 8 | 0 |
| FIFO | 32 | 12 | 8 | 0 |
| FIFO | 48 | 0 | 0 | 0 |
| Lexical | 16 | 12 | 4 | 0 |
| Lexical | 32 | 12 | 4 | 0 |
| Lexical | 48 | 0 | 0 | 0 |

Only the fixed controls generated replies. Each had verified answers to
protect on unrelated lookups. Both got eight ferry answers exactly right,
yet neither verified a single ferry answer. Even a response that names a
visible source can miss a second required source.

| Control | Required sources | Exact / 12 | Invalid / 12 | Verified / 12 |
|---|---|---:|---:|---:|
| FIFO | One | 12 | 1 | 11 |
| Lexical | One | 12 | 1 | 11 |
| FIFO | Two | 8 | 0 | 0 |
| Lexical | Two | 8 | 1 | 0 |

The control pass used 48 calls, 7,682 tokens, 12.04 wall seconds and 1.14 GiB
peak MLX allocation. The coding assistant wrote these synthetic development
cases and ran the probe. Two repeated templates and deliberately long filler
make this a check of observability. The evidence cannot establish accuracy
gains, generalization or retention on independent tasks. No control, search
policy, model or evaluation criterion changed.
