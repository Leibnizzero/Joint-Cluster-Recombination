# Small-class protection

[Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) and [Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) give a separate scale comparison. The original [protocol](PLAN.md) fixes a support panel and four disjoint query panels per dataset. Each panel has the original frequency and two complementary stress conditions. Design labels define the subsamples. At prediction time the query labels are withheld.

The root replay uses 24 archived pools × 2 upstream branches × 5 reference rotations. Each of the 240 records contains KMU and three constrained outputs. It checks the stored predictions, solver selections, index alignment and scoring labels without requiring the 24 original feature matrices. In this mode the feature byte check is explicitly skipped. The stored feature digests remain in the manifest. The full scale experiment is separate from the historical CIFAR and CUB front end.

## Rebuild the scale inputs from images

Use a workspace created by `python -B reproduce.py prepare --out runs/work`. Install the optional vision dependencies and prepare upstream repositories and weights in `runs/work/Semantic-Recoverability` as in the [engine instructions](../Semantic-Recoverability/README.md). For these tasks, use an authorized image directory with two children, `101_ObjectCategories` (class folders of image_*.jpg) and `jpg` (Oxford image_00001.jpg onward).

The examples use PowerShell from the repository root and assume this image directory is `datasets`. The first command reconstructs features for the exact archived IDs. It creates a fresh directory and will refuse to overwrite it. `from_images.py` points the upstream loader in that copy at the prepared model.

```powershell
python -B runs/work/KSmall01/from_images.py --data datasets --device cpu
Set-Location runs/work/scale_refit/KSmall01
python -B scripts/bank.py
python -B scripts/predict.py
python -B scripts/score.py
python -B scripts/audit.py
```

Caltech IDs are one-based positions in the sorted list of (class directory, file name) pairs excluding BACKGROUND_Google. Faces_easy is excluded from the study during task construction. Flower IDs come from image filenames. The panel indices preserve the original duplicate removal and support choice. Query IDs, support IDs, support labels and K are loaded from `indices`. Changes to floating-point kernels can affect the subsequent partitions. A fresh run is a numerical replication and has separate output records. The new summary, paired effects and class records are in `results/`.

The byte-preserved scripts `split.py` and `restore.py` document the creation of the original tasks and exact reconstruction from the historical natural matrices. They depend on the original private directory layout or feature caches. Neither script is required for this repository's standard replay or new image-based workflow. To avoid evaluating a fresh run against old predictions, never copy an old prediction directory into a new fit.
