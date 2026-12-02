**Dataset:** `longdoc-v1` · **cases:** 14 · **repetitions:** 3 · **temperature:** 0.0
**Providers:** `openai/gpt-4o-mini` · **Engines:** `rlm`
**Judge:** `openai/gpt-4o-mini` (prompt v2.0)
**Run:** 2026-12-02T13:14:44 → 2026-12-02T13:20:17 UTC · **total cost of this run:** $0.0832
**Run notes:** O1 baseline for issue #120 at master 08ffb3b (post-#77 loop, includes the #133 grep hint), rlm engine only. Judge is the same model as the one under test. pg1342.txt taken from the gutenberg.pglaf.org mirror (www.gutenberg.org returned 503), sha256 matches the pin.

| Provider / model | Engine | Cases | Accuracy | Judge (mean ± range) | Failed / timed out | Tokens in / out | Cost | TTFT p50 | Wall time (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| openai / gpt-4o-mini | `rlm` | 14 | 67% (24/36) | 3.61 ± 0.11 | 0 / 0 | 530,793 / 5,900 | $0.0832 | 20 ms | 4.0 s |

### Per case

| Case | Provider | Engine | Outcome | Match | Judge | Tokens | Cost | Time |
|---|---|---|---|---:|---:|---:|---:|---:|
| `docs-guide-synthesis` | openai | `rlm` | success | — | 2.20 | 11,228 | $0.0018 | 5.8 s |
| `docs-operations-needle` | openai | `rlm` | success | fail | 3.00 | 3,413 | $0.0005 | 1.8 s |
| `synthetic-5k-needle` | openai | `rlm` | success | pass | 3.20 | 7,011 | $0.0011 | 3.9 s |
| `synthetic-5k-refusal` | openai | `rlm` | success | pass | 5.00 | 10,365 | $0.0016 | 3.3 s |
| `synthetic-50k-needle` | openai | `rlm` | success | pass | 3.40 | 6,978 | $0.0011 | 2.4 s |
| `synthetic-50k-aggregation` | openai | `rlm` | success | pass | 4.00 | 7,459 | $0.0011 | 2.3 s |
| `synthetic-50k-refusal` | openai | `rlm` | success | pass | 5.00 | 24,861 | $0.0039 | 7.8 s |
| `rfc9112-synthesis` | openai | `rlm` | success | — | 4.20 | 27,693 | $0.0043 | 14.3 s |
| `rfc9112-aggregation` | openai | `rlm` | success | fail | 3.80 | 11,307 | $0.0018 | 3.7 s |
| `synthetic-150k-needle` | openai | `rlm` | success | pass | 3.40 | 7,079 | $0.0011 | 2.4 s |
| `synthetic-150k-aggregation` | openai | `rlm` | success | pass | 3.60 | 7,648 | $0.0012 | 2.2 s |
| `rfc9110-aggregation` | openai | `rlm` | success | fail | 4.80 | 8,085 | $0.0012 | 2.2 s |
| `gutenberg-pride-aggregation` | openai | `rlm` | success | pass | 3.60 | 8,117 | $0.0013 | 2.5 s |
| `gutenberg-pride-header-needle` | openai | `rlm` | success | fail | 2.00 | 6,892 | $0.0011 | 2.0 s |
