# Running the research engine

After running the top-level reproduction command, work inside the **generated** directory `runs/review/Semantic-Recoverability`. Follow the main README for the article tables. Internal CSV names T1 through T6 used by the engine refer to its legacy regression tests. Its original experiments correspond to supplementary analyses, with the aircraft comparison also used for current Table 6. Do not substitute its T1 to T5 for the current article. The plot saved as figure1 by the engine is a recovery-cost plot related to Figure 3.

## 1. Local workspace

The commands below start in the engine directory created by the top-level prepare command. For section 2, activate the main environment. Use section 4 to generate new embeddings in place of any unavailable archives.

## 2. Refit from the frozen DINOv2 embeddings

If you have authorized archived features, put them in this directory so that `features/cub2.npz` etc. exist. The companion has no query targets. Each matrix is checked against the split, normalization, shape, order and hash. To use raw images instead see section 4.

~~~powershell
conda activate semantic-k
python -B run.py smoke
python -B run.py predict --tasks cub2 --banks 0 --out runs/pilot
python -B run.py score --predictions runs/pilot --out runs/pilot_scores
python -B run.py predict --banks 0 1 2 3 4 5 --out runs/refit
python -B run.py score --predictions runs/refit --out runs/refit_scores
python -B run.py scope --out runs/scope
~~~

The pilot is optional. `predict` uses frozen upstream partitions by default. It loads input features and support metadata only, never the evaluation directory. The five seeds rotate as reference within a bank. Both branches are evaluated separately. Sealing records the prediction hashes, input hashes, solver metadata and timings. `score` checks the seal before opening the target arrays. Legacy T1–T3 require all four confirmation tasks and B0, T4–T5 additionally require B1–B5. Smaller runs produce per-start scores. A rerun writes differences without replacing archived predictions. `scope` uses the archived B0 candidate sets and features for the local-vs-global certificate on 40 outputs.

## 3. Independently solve the recovery problems

Use a separate environment for the CP-SAT binaries, particularly on Windows. The short demo checks the equal-metric example and the higher-order construction, including two integer formulations. `aggregate` independently replays the archived aircraft log. Fresh searches have time limits. Open bounds must stay open.

~~~powershell
conda create -n semantic-proof python=3.12 pip -y
conda activate semantic-proof
python -m pip install -r requirements-theory.txt
python -m pip check
python -B theory.py demo
python -B theory.py aggregate --out runs/air_replay
python -B theory.py solve --uid air_61f236e3a039a834 --q 14 --seconds 90 --workers 2 --out runs/air43_q14
~~~

Optional, long CPU runs. `history` re-solves the historical profiles. `boundaries` checks the frozen historical budget targets from counts without supplying their optimum. `air` repeats the published time-limited continuation, including prior certified bounds. It uses 3 concurrent jobs and 2 threads per solver in this command. To try only the ten boundary points use `--scope boundary` with a separate output directory. With the same job configuration, `history` and `air` can resume in their own folders.

~~~powershell
python -B theory.py history --jobs 3 --out runs/history
python -B theory.py boundaries --workers 2 --seconds 90 --out runs/targets
python -B theory.py air --scope curve --seconds 90 --workers 2 --jobs 3 --out runs/air_curve
~~~

A single historical partition can be specified with `--uid cifar1_b621d339550b48f0` for `history`. A single partition for `boundaries` can be specified with `--uid cub1_ddfc55f1a2d2c76a`. Never replace the original outcomes by a more favorable run. The independent `solve` command starts from the selected counts and uses the full, dropped-class-retention and dropped-identity models. It does not load the published optimal costs.

## 4. Optional upstream reproduction

Obtain the original OmniGCD source and checkpoint from its authors, subject to the applicable terms. The archived source version and file hashes are in `configs/upstream.json`. No third-party source, checkpoint or executable is embedded here. Use the upstream **CPU** pipeline with the listed seed bank. If the checkpoint is not available at the pinned commit, place the verified author-provided file in `upstream/checkpoints/omnigcd_gcdformer.pt`. A mismatch stops execution.

~~~powershell
conda create -n semantic-vision python=3.12 pip -y
conda activate semantic-vision
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip check
git -c core.autocrlf=false clone https://github.com/shield-ai/OmniGCD.git upstream
git -C upstream -c core.autocrlf=false checkout --detach 611702191a9b22c70e2431235e86380990f95e16
python -B run.py upstream --banks 0 1 2 3 4 5 --out runs/rebuilt_banks
python -B run.py predict --banks 0 1 2 3 4 5 --banks-dir runs/rebuilt_banks --out runs/recut
python -B run.py score --predictions runs/recut --out runs/recut_scores
python -B run.py upstream --tasks air --banks 0 --out runs/air_banks
~~~

To generate fresh features from licensed original datasets, first follow [the directory convention](docs/DATA.md). In the same vision environment, use the official DINOv2 revision below. This is a numerical replication. The reference embeddings came from a mix of archived and ONNX inference. Different runtime kernels can change t-SNE and all downstream results. Fresh arrays require new upstream partitions. `--fresh` relaxes only the feature-value digest. It still checks IDs, dimensions and support information. The paths below use PowerShell.

~~~powershell
git -c core.autocrlf=false clone https://github.com/facebookresearch/dinov2.git dinov2
git -C dinov2 checkout --detach 7764ea0f912e53c92e82eb78a2a1631e92725fc8
Invoke-WebRequest -Uri 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth' -OutFile dinov2_vitb14_pretrain.pth
python -B checks/air_split.py datasets/fgvc-aircraft-2013b/data
python -B extract.py --data datasets --device cpu --tasks cifar1 cifar2 cifar3 cub1 cub2 cub3 air --out runs/new_features
python -B run.py upstream --fresh --features runs/new_features --banks 0 1 2 3 4 5 --out runs/new_banks
python -B run.py predict --fresh --features runs/new_features --banks-dir runs/new_banks --banks 0 1 2 3 4 5 --out runs/new_predictions
python -B run.py score --predictions runs/new_predictions --out runs/new_scores
python -B run.py upstream --fresh --features runs/new_features --tasks air --banks 0 --out runs/new_air
~~~

Use only the four main tasks in `extract.py` if reproducing the clustering study alone. FGVC-Aircraft is a separate labeled diagnostic benchmark. The reproductions of the paper curves always take the named archived partitions. New partitions are distinct experiments and must never be substituted silently. If the original author-supplied ONNX model is available, install `onnxruntime==1.22.0` in a separate feature environment and add `--onnx /path/to/cls224_b16.onnx` to extraction on CPU. For DirectML on Windows use `onnxruntime-directml==1.22.0` instead and `--device dml`. Avoid mixing these backends in one environment.
