# Attribution and distribution

This repository contains the research implementation, frozen experimental assignments, numeric verification artifacts and derived indices. The data and software cited below have their own terms. Inclusion of an identifier or checksum does not grant permission to redistribute the underlying asset.

- [DINOv2, facebookresearch](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8). We use the ViT-B/14 CLS feature. Source and official checkpoint fingerprints are recorded in `configs/images.json`. Neither the model nor the source is vendored.
- [OmniGCD, shield-ai](https://github.com/shield-ai/OmniGCD/tree/611702191a9b22c70e2431235e86380990f95e16). We use an adapted support/query task and matched K-Means initialization. The license file in the source snapshot inspected for this release was a placeholder. Obtain rights and files from the upstream authors. No upstream code or weights are redistributed here.
- Dataset links and image ID conventions are in [data guide](Semantic-Recoverability/docs/DATA.md). The original feature matrices are excluded from this distribution. Follow applicable terms for derived data and annotations. The image reconstruction path does not require public redistribution of a feature archive.
- The implementation relies on NumPy, SciPy/HiGHS, scikit-learn, Matplotlib, Pillow and optional PyTorch, ONNX Runtime and OR-Tools. Refer to each project's distribution notices.
- This working copy does not assign an open-source license on behalf of the copyright holders. No third-party redistribution rights are granted by this repository.

- The small-class experiments use the [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) and [Oxford Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) collections. The distributed evidence consists of numerical results, split metadata and scoring targets. See the respective dataset providers for original assets.
