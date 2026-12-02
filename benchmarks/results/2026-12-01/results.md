**Dataset:** `longdoc-v1` · **cases:** 12 · **repetitions:** 3 · **temperature:** 0.0
**Providers:** `openai/gpt-4o-mini` · **Engines:** `rlm`
**Judge:** none — accuracy proxy only
**Run:** 2026-12-01T14:02:47 → 2026-12-01T14:04:50 UTC · **total cost of this run:** $0.0653
**Skipped cases (not fetched):** `gutenberg-pride-aggregation`, `gutenberg-pride-header-needle`
**Run notes:** O1 baseline for issue 120, master 711d0ac (post-#77 loop), rlm only; Gutenberg cases skipped (site down)

| Provider / model | Engine | Cases | Accuracy | Judge (mean ± range) | Failed / timed out | Tokens in / out | Cost | TTFT p50 | Wall time (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| openai / gpt-4o-mini | `rlm` | 12 | 70% (21/30) | — | 0 / 0 | 417,293 / 4,481 | $0.0653 | 28 ms | 3.4 s |

### Per case

| Case | Provider | Engine | Outcome | Match | Judge | Tokens | Cost | Time |
|---|---|---|---|---:|---:|---:|---:|---:|
| `docs-guide-synthesis` | openai | `rlm` | success | — | — | 11,192 | $0.0018 | 5.2 s |
| `docs-operations-needle` | openai | `rlm` | success | fail | — | 3,385 | $0.0005 | 1.4 s |
| `synthetic-5k-needle` | openai | `rlm` | success | pass | — | 7,011 | $0.0011 | 3.1 s |
| `synthetic-5k-refusal` | openai | `rlm` | success | pass | — | 10,237 | $0.0016 | 2.4 s |
| `synthetic-50k-needle` | openai | `rlm` | success | pass | — | 7,025 | $0.0011 | 3.0 s |
| `synthetic-50k-aggregation` | openai | `rlm` | success | pass | — | 7,459 | $0.0011 | 2.0 s |
| `synthetic-50k-refusal` | openai | `rlm` | success | pass | — | 24,866 | $0.0039 | 6.6 s |
| `rfc9112-synthesis` | openai | `rlm` | success | — | — | 33,910 | $0.0052 | 7.3 s |
| `rfc9112-aggregation` | openai | `rlm` | success | fail | — | 6,831 | $0.0011 | 1.8 s |
| `synthetic-150k-needle` | openai | `rlm` | success | pass | — | 7,031 | $0.0011 | 1.9 s |
| `synthetic-150k-aggregation` | openai | `rlm` | success | pass | — | 7,648 | $0.0012 | 2.4 s |
| `rfc9110-aggregation` | openai | `rlm` | success | fail | — | 12,858 | $0.0020 | 3.4 s |
