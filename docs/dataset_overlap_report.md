# Dataset Overlap Investigation

Comparison of overlapping UK vehicle datasets.

Matching specifications do not prove identical vehicle identity.

| Dataset A | Dataset B | Rows A | Rows B | Unique A | Unique B | Matching | Only A | Only B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ford.csv | focus.csv | 17965 | 5454 | 17783 | 4758 | 4324 | 13459 | 434 |
| merc.csv | cclass.csv | 13119 | 3899 | 12818 | 3797 | 3533 | 9285 | 264 |

## Interpretation

- Matching specifications are not confirmed duplicate vehicles.
- Records unique to either dataset should be preserved.
- Repeated specifications require separate investigation.
- No records were deleted or modified.
- A source-selection decision must be based on dataset coverage and provenance.