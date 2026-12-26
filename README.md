# Joint Cluster Recombination for Novel Category Discovery

**Neighborhood Support Constraints and Class Coverage**  
[中文说明](README.zh-CN.md) · [Main paired results](tables/T2.csv) · [Ablations](tables/T3.csv) · [Equations and implementation](Semantic-Recoverability/docs/FORMULAS.md) · [Data](Semantic-Recoverability/docs/DATA.md) · [Usage and attribution](NOTICE.md)

This repository studies how to reorganize a partition with a fixed number of clusters while retaining represented classes. It provides the label-free recombination algorithm, separate reference-label diagnostics, archived predictions, evaluation code and numeric tables for the manuscript. The experiment starts from the supplied, ordered image pools. It does not retrain the upstream open-set recognizer or estimate the number of classes.

## Reproduce the paper tables

Download the entire repository, extract it into a short path, and open a terminal in the directory containing `reproduce.py`. Do not unpack individual archives yourself. Use Python 3.12, keep assertions enabled and use a new output path for each invocation. The first two commands need only the standard library.

```shell
python -B reproduce.py verify
python -B reproduce.py quick --out runs/quick
```

**Quick** checks the release hashes, recomputes Tables 1–5 from result records, Table 6 from the archived cost intervals, and S9–S11 from the individual starts. To re-score archived partitions, use the **replay** command. The computations are offline after installing the dependencies. No image files, GPU, model download or CP-SAT installation is needed for either check.

```shell
conda create -n semantic-k python=3.12 pip -y
conda activate semantic-k
python -m pip install -r requirements.txt
python -m pip check
python -B reproduce.py replay --out runs/review
```

The replay runs six unit tests, recalculates the main experiment from saved predictions, re-scores the two small-class datasets, checks feasibility records and compares numeric cells with all six main tables and twelve supplementary tables. The output is in `runs/review/reconstructed/`, with a completion record in `runs/review/checks.json`. Reference CSVs supply headings and labels. Internal regression files use a different historical numbering scheme. Use only top-level `tables/` and the reconstructed outputs for the current paper.

For a longer check, the following invocation also recomputes the pre-recycling partition and verifies the saved recycled centers' assignments for every rotation. The default replay takes pre-recycling scores from the archive.

```shell
python -B reproduce.py replay --centers --out runs/with_centers
```

## Reading the evidence

| Paper | Scope | Evidence |
|---|---|---|
| [Table 1](tables/T1.csv) | Illustrative runs with **different** initializations | [Selection index and same-start counterparts](tables/T1_index.csv). Post hoc examples, unsuitable for estimating a method effect. |
| [Table 2](tables/T2.csv) | Matched comparisons of each step | [Per-bank results](tables/S5.csv) and all five reconstructions for [Omni](tables/S10.csv) and [2-D](tables/S11.csv) |
| [Table 3](tables/T3.csv) | Successor, objective and search ablations | [Asymmetric losses](tables/S1.csv), [small clusters](tables/S2.csv), [paired errors](tables/S3.csv) |
| [Table 4](tables/T4.csv) | Preservation and continuation | [Evaluation implementation](Semantic-Recoverability/src/evaluate.py) |
| [Table 5](tables/T5.csv) | Caltech-101 and Flowers-102 | [Scale changes](tables/S4.csv), [ACC and coverage](tables/S12.csv), [protocol](KSmall01/README.md) |
| [Table 6](tables/T6.csv) | FGVC-Aircraft recovery-cost bounds | [Verification](Semantic-Recoverability/src/proofs.py), [solver](Semantic-Recoverability/theory.py) |
| Supplement | Original bank and direct controls | [S6](tables/S6.csv), [S7](tables/S7.csv), [S8](tables/S8.csv), [S9](tables/S9.csv) |

Two branches share matched inputs. **Omni** is an adaptation of the OmniGCD pipeline to the frozen support/query sets. **2-D** uses the shared reduced representation before the learned transformation. In the code, `P` denotes an initial partition, `Warm` the consensus-space Lloyd result, `KMU` the center-recycling control, and `AllScale` the proposed joint recombination. The implementation key `Joint` denotes the fixed-scale ablation. ACC uses optimal assignment on true novel rows. Class representation also counts background in the cluster size.

The main comparison pairs stage, bank and reference initialization throughout. On the Omni branch the paired average change over center recycling is +0.286 percentage points on CIFAR-100 and +0.140 on CUB. Three of five banks improve in each dataset. On CUB the same runs add 35 class representatives and lose 64. The original joint performance criterion was not met. These are repeated runs on shared data, not independent dataset replications. The label-visible minimum-cost analysis does not choose a clustering output. It can leave intervals unresolved.

## Refit and independent checks

```shell
python -B reproduce.py prepare --out runs/work
cd runs/work/Semantic-Recoverability
python -B run.py figure --out runs/cost_curves
```

The program writes an intermediate recovery-cost plot named `figure1` corresponding to the analysis in Figure 3. For fresh feature extraction, upstream reconstruction, prediction, scoring, and independent optimization follow the [engine commands](Semantic-Recoverability/README.md) in the prepared workspace. See [KSmall01](KSmall01/README.md) for the separate scale protocol. Solver checks require a separate optional environment. Replaying witnesses cannot independently certify all archived lower bounds. New image features can change the resulting partitions.

Additional diagnostics after a replay, from the repository root, using the replay output directory:

```shell
cd runs/review
python -B paper/source_check.py
python -B paper/paired_cost.py
python -B paper/verify_bounds.py
```

The `archives/` files contain compressed numerical evidence used by the scripts. They include identifiers, support information, scoring labels, partitions and proof records. No raw images, feature matrices for model fitting, upstream source trees, checkpoints or personal correspondence are bundled. The checks in `SHA256.json` protect against accidental data changes. Source comments and lower-level test outputs sometimes use historical figure and equation numbering. The [equation map](Semantic-Recoverability/docs/FORMULAS.md) and [table files](tables) use the current numbering. The reference run used Windows and Python 3.12.7. Precise hardware runtimes are not reproduction targets.
