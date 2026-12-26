# Data contract

## Fixed pools

K counts novel output clusters, not known plus novel classes. Query pools are ordered by released ID arrays. Background is the known-class contamination retained by the frozen route. It is encoded as K, never supplied as a new cluster. Target indices are zero-based within task. Numbers below come from the released arrays.

| Key | Known at stage | K | Query | True novel | Background | Support |
|---|---:|---:|---:|---:|---:|---:|
| cifar1 | 40 | 20 | 11,418 | 10,727 | 691 | 200 |
| cifar2 | 60 | 20 | 11,491 | 10,538 | 953 | 200 |
| cifar3 | 80 | 20 | 11,278 | 9,675 | 1,603 | 200 |
| cub1 | 80 | 40 | 2,242 | 1,803 | 439 | 400 |
| cub2 | 120 | 40 | 2,243 | 1,719 | 524 | 400 |
| cub3 | 160 | 40 | 2,235 | 1,819 | 416 | 400 |
| air | 50 | 50 | 1,998 | 1,665 | 333 | 250 |

CIFAR and CUB use frozen MSDC-V7 and native RCTV routing. The fixed pool, rather than retraining that front end, defines the experiment. Original inputs include previously fitted cross-stage statistics. Repeated images and historical selection preclude interpreting stages as independent tests. S1 contributes to historical cost curves. The clustering comparisons use S2/S3. Support uses five images per **initial** known class throughout. A later stage with more known classes does not get a larger support set. The same images can reappear in different stages.

## Files

- `configs/protocol.json` gives matrix hashes, task sizes, group counts, methods, banks and limits. `configs/repeat.json` records the original repeated-bank plan, `historical.json` the historical solver plan, `route_provenance.json` the parent route fingerprints. `configs/archive_hashes.json` identifies private source transfers, which are not required.
- `data/splits/*.npz` contains ordered `ids`, support IDs `sid` and known labels `sy`. Optional `features/*.npz` adds row-normalized float64 matrices `x` and `sx` with 768 columns. ID fingerprints are little-endian int64 SHA-256. Query and support IDs are disjoint in each task. `data/evaluation` is for scoring and split audits only. Public availability of labels allows inspection, but the inference code must not read them. The seal detects accidental changes, not adversarial use of labels.
- `data/banks/B{bank}_{task}.npz` provides both upstream partitions per seed. `data/predictions` contains 240 files of labels, selected columns, library, unit weights, inverse indices, base columns, full eligibility and integer objective. `C` is units by candidate clusters. `H` is registered rows by candidates. `inv` maps input rows to units. `base` indexes the KMU columns. Candidate IDs have meaning only within a single file.
- `data/historical` supplies historical method partitions and direct feature clustering as **input objects** to a labeled diagnostic. They are not competing new-method results. Deduplication uses actual membership up to relabeling within stage. `data/theory/tables.json` stores 159 historical and 10 aircraft tables. `historical_trials.zip` stores solved targets, bounds and integer witnesses. `frontier.csv` contains 1,438 targets and `unique.csv` 159 partitions. `budget.csv` records 126 eligible next-coverage targets. `pair_audit.csv` is only the supplemental subset. `aggregate25.csv` holds the next checks on the 25 CUB exceptions.
- `data/theory/air_start` contains pre-existing budget bounds and witnesses, `air_early.csv` the first short checks, `air_boundary.csv` the additional threshold bounds and `air_trials.zip` 394 solver logs. `src/proofs.py` combines valid bounds and reconstructs `aircraft_cost_intervals.csv` and `aircraft_key.csv`. When time runs out the same objective can have different bounds. Use the archive for historical numbers, the independent solve for verification. Time-limited logs alone do not prove optimality.
- `reference/T*.csv` preserves manuscript cells. `checks/counts.jsonl` contains compressed class × KMU × output counts, used for a separate audit of Tables 4–5. Each row of `per_start.csv` is an output, not an independent dataset. `per_bank.csv` and `all_controls_B1_B5.csv` retain supplementary and unfavorable controls.

## Optional original images

Follow the dataset providers' terms. Keep files outside Git. Set `--data` to the parent containing the following extracted folders.

| Dataset | Expected relative path | ID convention |
|---|---|---|
| [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | `cifar-100-python/train` and `test` | Zero-based rows of train followed by test. Both pickles checked against SHA-256 before decoding, use only image data. |
| [Caltech–UCSD Birds 200](https://www.vision.caltech.edu/datasets/cub_200_2011/) | `CUB_200_2011/images.txt` and `images/` under that folder | Original one-based image ID. Preserve the original metadata bytes. |
| [FGVC-Aircraft](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/) | `fgvc-aircraft-2013b/data/images/0000000.jpg`, using each real seven-digit ID | Ordered indices for 50 known and 50 novel variants in `data/evaluation/air_class_ids.json`. Test pool contains all novel examples plus a seed-0 fifth of known images. Support from trainval. |

For Aircraft, run `checks/air_split.py` against the two original variant files. The split definition follows the project's aircraft OSR class list, with held-out levels concatenated Hard, Medium, Easy. The algorithm receives a frozen support/query task. Its ten upstream partitions are used only for the external recovery-cost study.

The image path uses RGB, bicubic resize of the shorter side to 256, center crop 224, channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Use frozen DINOv2 ViT-B/14 CLS vectors with L2 normalization. No finetuning. Unlabeled reorganization sees the same high-dimensional vectors for both branches. GCDFormer receives masked query labels and labeled support. The 2-D K-Means branch shares the support/query embedding but does not read the support labels to cluster the points. This is an adaptation of OmniGCD, not a reproduction of its leaderboard protocol.
