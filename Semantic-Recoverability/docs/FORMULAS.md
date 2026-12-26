# Equations, invariants and entry points

Numbering follows the current manuscript. Inline comments in archived source files can use older equation numbers. Match functions using this document. `provenance.json` records source hashes and function locations. Packaging changed imports, I/O boundaries and command interfaces. The proposal, scoring, successor and selection rules follow the frozen functions. Table and figure presentation is rebuilt separately.

## Reference-label diagnostic, equations (1)–(16), Appendices A and B, Algorithm 2

Use a $(K+1)\times K$ table $T$ of true class by initial cluster counts. Row $K$ is background, included in cluster sizes $s_j$ but ineligible for class coverage. The size of target class $i$ is $r_i$. The strict test is $2T_{ij}>\max(r_i,s_j)$. Ties fail. An old cluster has a successor when their overlap exceeds half of both sizes. A category can keep a representative in a different cluster. These two requirements are checked separately.

For moved counts $U_{ijg}$ preserve $\sum_g U_{ijg}=T_{ij}$. The partition distance is $N-\max_\pi\sum_{ij}U_{ij,\pi(j)}$. The full diagnostic preserves pre-existing represented classes and all cluster identities while seeking at least $q$ represented categories. A perfect strict-majority continuation supplies the maximum-overlap correspondence. A minimum computed after dropping identity must still use assignment distance.

| Equations | Entry points | Executable check |
|---|---|---|
| 1–8, A1–A4 | `src/recover.py: compatible, represented, check, replay`, `theory.py: demo` | Two tables with row/column sizes (2,3,5), ACC 0.5, equal ARI and NMI, one original representative. Costs at q=3 are 3 and 2. |
| 9–16, A5–A6, B1–B7 | `src/historical.py: compact, stronger, independent, curve, profile`, `src/recover.py: edge, solve, restore` | Assignment, compatibility and supply constraints. The CP and MILP paths are both exercised by the synthetic checks. |
| Higher-order example | `src/examples.py: example`, `theory.py: demo` | At b=2,3 the full, pair, pair plus aggregate and pair plus positive-demand aggregate costs are (6,4,4,5) and (9,6,6,7). Numerical examples check the implementation, not the general proof. |
| Curves and ablations | `src/air_curve.py: current, route, compute`, `src/proofs.py: check_history, audit, check_relax` | Full and relaxed solves, witness replay, interval closure, budget and strict-gap checks. |

After fixing a partial matching $i\mapsto j(i)$, let $h_i$ be required imports and $e_j$ the available exports. Let $P$ equal $T$ on target rows with each matched cell set to zero. For any subset $S$ of target classes, the supply test is

$$
\sum_{i\in S}h_i\leq\sum_j\min\left(e_j,\sum_{i\in S}P_{ij}\right).
$$

The full model enforces simultaneous supply by integer flows together with marginal, matching, strict-majority and capacity constraints. `L2` checks singleton and pair constraints. `all` adds the aggregate across matched rows. `positive` checks the aggregate restricted to positive-demand rows. Rows with zero demand can contribute capacity to the former. Each relaxation can choose its own matching. A deficit found for one matching does not by itself prove a gap in the optimum. A strict gap requires the full lower bound to exceed the relaxed upper bound. Equal costs require both intervals to collapse to the same value. All other cases remain unresolved. The full bounds can be tightened across increasing targets. No monotonicity across q is imposed on dynamic aggregate relaxations.

## Unlabeled reorganization, equations (17)–(35), Algorithm 1

1. `src/upstream.py: pair`, `src/recombine.py: run`, `src/alignment.py`. Five upstream partitions are aligned to the current reference by maximum overlap. A sample is represented by five concatenated one-hot vectors. The direct comparison `P` is the current single partition.
2. `src/centers.py: warm, relocate`. Lloyd iterations start from cluster means. Remove a center with minimum total distance penalty to the second nearest center and split the center with largest distortion. Perturbation magnitude is 0.01 times root mean squared distortion for the split cluster. Accept strict improvement. Degeneracy, emptiness or six consecutive failures stop the procedure. `KMU` is the resulting shared control. No target labels are available.
3. `src/exchange.py: compress, split_centers, proposal` and `src/joint.py: ward, library`. Identical five-vote signatures define units $u$ of weight $w_u$. The program asserts that each lies inside one KMU cluster. Each admissible binary split is scored by $ab\|\bar v_+-\bar v_-\|^2/(a+b)$. Keep the best axis per splittable cluster. Pair it with a different released center. Weighted Lloyd solutions, the original partitions, individual units, and single-cluster or neighboring-pair Ward subsets give a deduplicated library $C$. KMU columns remain feasible. The candidate library limits the optimum.
4. `src/joint.py: parts, radial, system` and `src/prefix.py: objective`. A unit ranks all query vectors by dot product with its vector sum, using stable order. $M=\lfloor N/K+1/2\rfloor$. For column $c$ of size $s_c$ and $a_{uc}$ of its members in this prefix, its contribution is

$$
r_{uc}=C_{uc}\max\{0,\min(2a_{uc}-M,\ a_{uc}-\lfloor s_c/2\rfloor)\}.
$$

   The integer primary score is $R_c=\sum_u w_u r_{uc}$. An original cluster is registered if units with positive margin contain more than half of it. A successor must have shared positive-support members amounting to more than half of both cluster sizes. Ordinary membership overlap does not enforce shared support. For original size $s$ with $2s\leq M$, `prefix.build_rows` checks lengths $1,\ldots,2s-1$. Only active lengths count and the eligible successor sets are intersected. If none are active no row is added. Prefix extension changes eligibility only. It does not rescale the objective.
5. `src/joint.py: solve, valid` and `src/prefix.py: output`. With binary selection $z$ and registered rows $H$, solve

$$
\max_{z\in\{0,1\}^{|\mathcal C|}}\sum_c z_c[(N+1)R_c+s_c\,{\bf1}\{c\in\mathcal C_0\}],
\qquad Cz=\mathbf1,\quad Hz=\mathbf1,\quad \mathbf1^\top z=K .
$$

   The second term rewards retained original columns and is at most $N$. HiGHS uses relative MIP gap 0 and 15 seconds per solve. A time-limited run retains the better feasible incumbent or the original solution. Inspect status before claiming optimality. Reuse is allowed for identical rows and a solved fixed-scale optimum. Feasibility and selected-column reconstructions are checked again at scoring.

### Names in the output

| ID | Role |
|---|---|
| AllScale | Full method. Expanded eligibility check for small original clusters. |
| Joint / Size | Single global prefix / additional check at the original cluster size only. |
| Radius / Overlap | No successor protection / strict membership overlap on registered clusters. |
| BalanceG / CountG | Negative size deviation / binary positive-support mass, both with full eligibility. |
| Move3 | Same library, scores and eligibility, up to three columns replaced per local improvement. `src/exact.py: local`. |
| CellWardSplit / CellMSC | Unit-level Ward split/merge and merge–split controls. |
| CellLloyd / CellSphere / CellKMU | Weighted unit controls on visual features. |
| ImageLloyd / ImageSphere | Image-level visual controls. See `src/geometry.py: benchmark`. |
| kmeans / mini / spectral / ward | Direct feature clustering in `src/classical.py`. Ward is deterministic. |

## Connecting the two experiments, equations (36)–(43)

- `src/evaluate.py: boundary` and `checks/verify_counts.py` independently audit original-to-new contingency tables. Given original true overlap $a$, class size $r$, cluster size $s$, outgoing mass $u$ and net size change $\Delta s$, $2(a-u)>\max(r,s+\Delta s)$ suffices to retain that representative. For a continuing cluster with net class count change $\Delta a\geq0$, the class loses its representative exactly when $\Delta s-2\Delta a\geq 2a-s$. The switch to another cluster is then impossible since the successor still contains a strict majority of that class. Only outputs meeting both retention requirements give a feasible recovery-cost upper bound at their observed coverage. These tests use ground truth offline.
- `src/diagnostics.py: minswap, case` reproduce the original 40 local/global comparisons. Equation (40) minimizes the number of discarded Move3 columns subject to the same constraints and at least one extra unit of **primary** score. Zero encodes equal local/global scores, −1 an unresolved solve. The computed radius is unrelated to the number of true classes in a violated supply cut.
- `src/metrics.py: match, errors, calc` and `src/evaluate.py: tables` use only true novel rows for ACC, ARI, arithmetic NMI and pair errors. ACC uses an optimal one-to-one mapping for each output. `fixed` and `damaged` use the KMU correspondence. `rematch` isolates the difference due to assignment. For table $T$ with background removed, splits are $\sum_i\binom{r_i}{2}-\sum_{ij}\binom{T_{ij}}{2}$ and merges use target-only column sizes in the first sum. Representative purity always includes background.

No term in Algorithm 1 computes the labeled demands in Algorithm 2. Neither an approximation guarantee for recovery cost nor a monotonic ACC guarantee follows from the integer objective.
