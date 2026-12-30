# Numerical verification

Use Python 3.10 or later and its standard library. Run from the verification directory.

```text
python -B build_tables.py
```

Tables 2–5 and S12 and the stage breakdown are recalculated from archived records. Tables 1, 6 and S1–S11 are checked against archived tabulations. The check for Table 6 also tests the totals for the 394 incremental targets and ten boundary cases. It does not rerun the optimizers. To regenerate the checked tables in a separate directory, use python -B build_tables.py --out new_tables.

The tables directory holds manuscript tables as CSV, with group labels repeated across merged cells. T1_index.csv traces selected values to their starts. KMU and JCR illustrative scores in Table 1 do not use a common selection rule. Use Table 2, paired_stages.csv and Table S5 for matched comparisons. Counts over starts reuse images. The audit directory holds per-start metrics. KSmall01/results holds the neighborhood-scale experiments. The reconstructed directory contains the archived comparison tables. The curves directory supplies the two historical datasets and the aircraft cost intervals used in Figure 3. The figure script uses the lower bound for connecting lines and draws vertical intervals for unresolved estimates.

The stored tables and field labels have been translated where applicable. No new training, model selection or clustering is performed. This directory is a table-verification supplement, not a replacement for the experimental code and datasets.
