# Joint Cluster Recombination for Novel Category Discovery

## English manuscript tables and verification files

For the English manuscript, use the tables in this directory. The [original release](../README.md) retains its Chinese reference tables because its replay scripts use the original layouts. The two directories report the same experiments. They are not independent runs.

* [Supplementary material](Supplementary_Material.pdf) contains Tables S1–S12, metric definitions and explanatory notes.
* [English tables](verification/tables/) contains Tables 1–6 and S1–S12 in CSV format.
* [Table 1 selection index](verification/tables/T1_index.csv) identifies the run for each illustrative score. These scores use different selection rules. Use [Table 2](verification/tables/T2.csv) and [Table S5](verification/tables/S5.csv) to compare methods at matched starts.
* [Per-start records](verification/audit/), [small-cluster records](verification/KSmall01/results/) and [recovery cost data](verification/curves/) support the numerical checks.

### How to verify the results

From the repository root, use Python 3.10 or later. The first command needs only the standard library. The second also requires Matplotlib and the Arial font.

```bash
python -B Manuscript_EN/verification/build_tables.py
python -B Manuscript_EN/Figure_files/plot_figures.py
```

The first command recomputes Tables 2–5 and S12 and the stage breakdown from the archived records. It checks the other tables against existing tabulations. See the [verification notes](verification/README.md) for the scope of each check. The second command writes the diagrams and recovery curves to `Manuscript_EN/Figure_files/redrawn/`. See the [root instructions](../README.md) for replay from saved predictions.

### How the layouts correspond

| English manuscript | Location in the original release |
|---|---|
| Table 2 | The KMU and JCR columns match Table 2. The English table includes paired differences, their standard deviations and the net change in class coverage. |
| Table 3 | The English table adds a KMU reference row before the ablation rows. |
| Table 5 | ACC, retention and rare-class coverage are in the original Table S12. New representatives are reported in the original Table 5 gain/loss column. |
| Table S12 | The English table reports ARI, NMI and gains/losses. A dash marks the reference method when gains and losses are relative to that method itself. |

The original images and model weights are not distributed here. See [data sources and protocol](../Semantic-Recoverability/docs/DATA.md) and [attribution](../NOTICE.md).
