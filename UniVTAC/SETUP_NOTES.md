# UniVTAC Setup Notes and Handoff

This document records the environment, code changes, bugs fixed, data layout, commands, and current baseline results from the `lift_bottle` ACT/ViTAL reproduction work.

The GitHub repository is `chloeqxq/LaWM-VT`. The intended repository layout is:

```text
LaWM-VT/
  UniVTAC/
    README.md
    policy/
    scripts/
    envs/
    third_party/
    ...
```

On this PC, the working paths were:

```text
/home/qixin/lawm-vt/UniVTAC
/home/qixin/lawm-vt/IsaacLab
```

For a fresh machine, clone the repo and work from:

```bash
git clone https://github.com/chloeqxq/LaWM-VT.git
cd LaWM-VT/UniVTAC
```

## 1. Environment Information

Environment used on this PC:

```text
OS: Arch Linux, kernel 6.18.8-arch2-1
GPU: NVIDIA GeForce RTX 3090, 24 GB
NVIDIA driver: 590.48.01
CUDA compiler: 12.4, nvcc V12.4.131
Python: 3.10.20
Conda env name: UniVTAC
Isaac Lab path: /home/qixin/lawm-vt/IsaacLab
UniVTAC path: /home/qixin/lawm-vt/UniVTAC
```

Key package versions in the `UniVTAC` conda environment:

```text
cmake: 3.26.4
python: 3.10.20
setuptools: 80.9.0
torch: 2.7.0+cu128
torchvision: 0.22.0+cu128
numpy: 1.26.4
h5py: 3.16.0
scipy: 1.15.3
opencv-python/cv2: 4.11.0
einops: 0.8.2
pyyaml: 6.0.3
tqdm: 4.67.3
matplotlib: 3.10.9
gymnasium: 1.2.0
```

Recommended environment setup on a new machine:

```bash
conda create -n UniVTAC python=3.10 -y
conda activate UniVTAC

# Important: system CMake may be too new on Arch/HPC images.
conda install -y cmake=3.26

# Avoid flatdict/pkg_resources build failure.
python -m pip install "setuptools==80.9.0"

# Install UniVTAC Python requirements.
cd /path/to/LaWM-VT/UniVTAC
python -m pip install -r requirements.txt
```

Isaac Lab / Isaac Sim notes:

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export ISAACLAB_PATH=/path/to/IsaacLab

cd /path/to/IsaacLab
./isaaclab.sh --install

# If flatdict or isaaclab main package fails:
conda activate UniVTAC
python -m pip install "setuptools==80.9.0"
python -m pip install "flatdict==4.0.1" --no-build-isolation
python -m pip install -e /path/to/IsaacLab/source/isaaclab --no-build-isolation
```

On HPC or RunPod, ensure the rented instance has:

- NVIDIA GPU with working driver and CUDA runtime.
- Enough disk for Isaac Sim/Lab plus data/checkpoints. The local reproduction data and checkpoints used about 20+ GB before counting Isaac assets.
- A display/headless-compatible Isaac Sim setup. The eval scripts run headless with livestream settings from Isaac Lab.
- Git LFS installed before pulling assets.

## 2. Code Modifications Made

### `eval_policy.sh`

Change:

- Added an optional fifth argument, `TOTAL_NUM`, defaulting to `20`.
- Passes `--total_num $TOTAL_NUM` into `scripts/eval_policy.py`.

Why:

- We needed reproducible 5-episode sanity evals and 20-episode baseline evals without editing Python each time.

Usage:

```bash
bash eval_policy.sh lift_bottle demo ACT/deploy 0 20
bash eval_policy.sh lift_bottle demo ViTAL/deploy 0 20
```

### `scripts/eval_policy.py`

Change:

- If `deploy_config['instuction_file']` is `null`, `instructions` is now `None`.
- During reset, it calls:

```python
task.reset(seed=seed)
```

instead of passing fake instructions like `["Empty"]`.

Why:

- Passing fake instructions changed reset behavior and consumed randomness differently from data collection.
- This made train/eval initial conditions less consistent.

Root cause:

- `lift_bottle` does not use language instructions, but the old eval path still supplied dummy instruction text.

### `policy/ACT/deploy_policy.py`

Change:

- Added compatibility for both tactile key conventions:

```text
tactile/left_tactile/rgb_marker
tactile/right_tactile/rgb_marker
```

and

```text
tactile/left_gsmini/rgb_marker
tactile/right_gsmini/rgb_marker
```

Why:

- Downloaded official demos used `left_gsmini/right_gsmini`.
- Current local simulator observations used `left_tactile/right_tactile`.

Root cause:

- Environment/data schema changed names for the same GelSight tactile sensors.

### `policy/ViTAL/process_data.py`

Change:

- Dynamically detects whether raw HDF5 has `left_tactile/right_tactile` or `left_gsmini/right_gsmini`.
- Uses the detected paths for preprocessing.

Why:

- ViTAL preprocessing originally failed or silently used the wrong assumptions when processing local simulator demos.

Root cause:

- Same tactile key mismatch as ACT deploy.

### `policy/ViTAL/deploy_policy.py`

Changes:

- Checkpoint directory is now selected from `deploy.yml` field `name`.
- Keeps a fallback to the old `task_name-task_config` convention.
- Added optional observation debug logging controlled by:

```bash
export VITAL_DEBUG_OBS=1
```

Why:

- Old checkpoint path inference was ambiguous and failed with multiple lift-bottle checkpoint folders and symlinks.
- The debug mode helped compare live simulator observations against training-data observations.

Root cause:

- ViTAL checkpoint folders were not consistently named across training, deployment, and symlinked experiments.

### `policy/ViTAL/deploy.yml`

Important current fields:

```yaml
policy_name: ViTAL
task_name: lift_bottle
task_config: demo
instuction_file: null
checkpoint: "policy_best"
name: "lift_bottle-demo_0"
temporal_agg: true
dropout: 0.025
```

Why:

- This points eval at the new locally reproduced ViTAL checkpoint:

```text
policy/ViTAL/act-ckpt/lift_bottle-demo_0/policy_best.ckpt
```

### `policy/ViTAL/policy.py`

Changes:

- Deployment normalization now matches ViTAL training:

```python
action_qpos_mean = (qpos_mean + action_mean) / 2
action_qpos_std = (qpos_std + action_std) / 2
```

- `pre_process()` and `post_process()` both use that combined scaler.
- Checkpoint loading respects `deploy.yml` field `checkpoint`, e.g. `policy_best` or `policy_last`.
- Added optional action debug logging:

```bash
export VITAL_DEBUG_ACTIONS=1
```

Why:

- The old deploy path normalized qpos and denormalized actions with separate statistics, while training used a combined qpos/action scaler.

Root cause:

- Train/deploy normalization mismatch caused bad closed-loop rollout actions even when offline predictions looked plausible.

### `policy/ViTAL/clip_pretraining.py`

Change:

- Tactile image tensors are now divided by `255.0` before normalization:

```python
gelsight_data = torch.tensor(gelsight_data, dtype=torch.float32) / 255.0
```

Why:

- The ViTAL CLIP tactile encoder expected tactile images in `[0, 1]` before mean/std normalization.
- The old code fed `0-255` float values into normalization.

Root cause:

- CLIP pretraining had a tactile input distribution bug. This was the most important ViTAL reproduction fix.

## 3. Known Bugs and Fixes

### CMake 4.x breaks Isaac Lab install

Symptom:

```text
egl_probe / old CMakeLists.txt rejected by system CMake 4.x
```

Fix:

```bash
conda activate UniVTAC
conda install -y cmake=3.26
cmake --version
```

Root cause:

- Arch system CMake was too new for part of the Isaac Lab dependency build.

### `setuptools` / `pkg_resources` / `flatdict` failure

Symptom:

```text
ModuleNotFoundError or build failure involving pkg_resources
flatdict failed to build/install
isaaclab main package missing
```

Fix:

```bash
conda activate UniVTAC
python -m pip install "setuptools==80.9.0"
python -m pip install "flatdict==4.0.1" --no-build-isolation
python -m pip install -e /path/to/IsaacLab/source/isaaclab --no-build-isolation
```

Root cause:

- Newer `setuptools` removed or changed `pkg_resources` behavior expected by `flatdict==4.0.1`.

### `nvidia-smi` false failure in sandbox

Symptom:

```text
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver
```

Fix:

- Run outside restricted sandbox or ensure RunPod/HPC container exposes GPU devices.
- On this PC, non-sandbox `nvidia-smi` correctly showed RTX 3090 and driver `590.48.01`.

### Git LFS / large assets

Symptom:

- USD/mesh/texture/checkpoint files appear as tiny pointer files.
- Simulator assets missing or corrupted.
- GitHub warns about large files.

Fix:

```bash
git lfs install
git lfs pull
```

Notes:

- The GitHub repo contains code only from tracked files.
- Large local reproduction artifacts such as raw demos, processed data, checkpoints, and videos must be copied separately.

### Tactile HDF5 key mismatch

Symptom:

```text
KeyError: left_tactile
KeyError: left_gsmini
```

Fix:

- Code now supports both key styles:

```text
tactile/left_tactile/rgb_marker
tactile/right_tactile/rgb_marker
tactile/left_gsmini/rgb_marker
tactile/right_gsmini/rgb_marker
```

Root cause:

- Official downloaded demos and current simulator demos use different names for the same tactile streams.

### ViTAL 0% closed-loop performance

Symptom:

- Old ViTAL checkpoint evaluated at `0/20`.
- Offline action prediction on training data looked reasonable, but live closed-loop rollout failed.

Fixes applied:

- Recollected local demos from the current simulator.
- Reprocessed local demos.
- Fixed CLIP tactile image scaling.
- Retrained ViTAL CLIP and policy.
- Fixed qpos/action deploy normalization.
- Fixed deploy checkpoint selection.
- Fixed eval reset instruction handling.

Root cause:

- Combination of train/eval observation distribution mismatch, tactile preprocessing mismatch, and deploy normalization/config mismatch.

### Offline debug `downsample_factor` issue

Symptom:

```text
HDF5Handler.load_hdf5() got unexpected keyword argument downsample_factor
```

Fix:

- For offline debug scripts, use `HDF5Handler().gather_hdf5()` / `batch_gather_hdf5()` paths matching current helper signatures.

Root cause:

- Debug script used an outdated helper API signature.

## 4. Data Paths and HDF5 Schemas

### Official downloaded data

Observed local cache path:

```text
/home/qixin/.cache/modelscope/hub/datasets/byml2024/UniVTAC/lift_bottle/clean/0.hdf5
```

Important raw HDF5 fields:

```text
actor/bottle
actor/wall
embodiment/ee
embodiment/joint
observation/head/rgb
observation/wrist/rgb
tactile/left_gsmini/rgb_marker
tactile/right_gsmini/rgb_marker
step
```

### Local current-simulator demos

Path on this PC:

```text
/home/qixin/lawm-vt/UniVTAC/data/lift_bottle/demo/hdf5/
```

Size:

```text
about 12 GB
```

Important raw HDF5 fields:

```text
actor/bottle
actor/wall
embodiment/ee
embodiment/joint
observation/head/rgb
observation/wrist/rgb
tactile/left_tactile/rgb_marker
tactile/right_tactile/rgb_marker
step
```

These files are not in GitHub. Copy them separately to a new machine if you want to reproduce the local ViTAL training exactly.

Example copy:

```bash
rsync -avP /home/qixin/lawm-vt/UniVTAC/data/lift_bottle/demo/hdf5/ \
  user@server:/path/to/LaWM-VT/UniVTAC/data/lift_bottle/demo/hdf5/
```

### Processed ViTAL data

Path:

```text
/home/qixin/lawm-vt/UniVTAC/policy/ViTAL/data/lift_bottle-demo-50/
```

Size:

```text
about 5.4 GB
```

Processed HDF5 fields:

```text
action
observations/ee
observations/qpos
observations/images/cam_high
observations/images/cam_left_tactile
observations/images/cam_right_tactile
```

### ViTAL CLIP models

Path:

```text
/home/qixin/lawm-vt/UniVTAC/policy/ViTAL/clip_models/lift_bottle-demo-50/0/
```

Size:

```text
about 1.3 GB
```

Important files:

```text
epoch_1499_gelsight_encoder.pth
epoch_1499_vision_encoder.pth
epoch_1499_gelsight_projection.pth
epoch_1499_vision_projection.pth
```

### ViTAL policy checkpoint

Path:

```text
/home/qixin/lawm-vt/UniVTAC/policy/ViTAL/act-ckpt/lift_bottle-demo_0/
```

Size:

```text
about 2.5 GB
```

Important files:

```text
policy_best.ckpt
policy_last.ckpt
dataset_stats.pkl
args.json
train_history.pkl
validation_history.pkl
```

Current `deploy.yml` expects:

```text
policy/ViTAL/act-ckpt/lift_bottle-demo_0/policy_best.ckpt
```

### Symlink notes

One existing ViTAL symlink observed locally:

```text
policy/ViTAL/act-ckpt/lift_bottle-demo -> lift_bottle-lift_bottle_demo
```

During earlier ACT debugging, a checkpoint-name symlink was also used to match script expectations:

```bash
ln -s lift_bottle_demo-50 demo-50
```

On a new machine, prefer setting config paths correctly. Use symlinks only when an existing script hardcodes a folder naming convention.

## 5. Training and Evaluation Commands

Always start from:

```bash
cd /path/to/LaWM-VT/UniVTAC
conda activate UniVTAC
export ISAACLAB_PATH=/path/to/IsaacLab
export OMNI_KIT_ACCEPT_EULA=YES
```

### Data collection

Collect local demos:

```bash
bash collect_data.sh lift_bottle demo 0 1 50 50
```

Arguments:

```text
TASK_NAME=lift_bottle
CONFIG_NAME=demo
GPU=0
START_SEED=1
MAX_SEED=50
EPISODE=50
```

Parallel collection wrapper:

```bash
bash parallel_collect.sh lift_bottle demo 0 3
```

### ACT process/train/eval

Official wrapper:

```bash
cd policy/ACT
bash one.sh lift_bottle demo 0 train_config_tactile_full 50
```

Lower-level commands:

```bash
cd policy/ACT
bash process_data.sh lift_bottle demo 50
bash train.sh lift_bottle demo 50 0 0 train_config_tactile_full
cd ../..
bash eval_policy.sh lift_bottle demo ACT/deploy 0 20
```

The final eval command expands to:

```bash
python scripts/eval_policy.py lift_bottle demo ACT/deploy --total_num 20
```

### ViTAL process/train/eval

Official wrapper:

```bash
cd policy/ViTAL
bash one.sh lift_bottle demo 0
```

Lower-level reproduction commands:

```bash
cd policy/ViTAL
bash process_data.sh lift_bottle demo 50
python clip_pretraining.py lift_bottle demo 50
bash train.sh lift_bottle demo 50 0
cd ../..
bash eval_policy.sh lift_bottle demo ViTAL/deploy 0 20
```

The ViTAL policy train script uses:

```bash
python imitate_episodes.py --config config.json \
  --save_dir ./data/lift_bottle-demo-50 \
  --name lift_bottle-demo \
  --batch_size 64 \
  --kl_weight 10 \
  --z_dimension 32 \
  --num_epochs 4000 \
  --dropout 0.025 \
  --chunk_size 20 \
  --backbone clip_backbone \
  --gelsight_backbone_path clip_models/lift_bottle-demo-50/0/epoch_1499_gelsight_encoder.pth \
  --vision_backbone_path clip_models/lift_bottle-demo-50/0/epoch_1499_vision_encoder.pth
```

For eval with explicit episode count:

```bash
python scripts/eval_policy.py lift_bottle demo ViTAL/deploy --total_num 20 --start_seed 1
```

Debug env vars:

```bash
export VITAL_DEBUG_OBS=1
export VITAL_DEBUG_ACTIONS=1
```

Unset them for real eval:

```bash
unset VITAL_DEBUG_OBS
unset VITAL_DEBUG_ACTIONS
```

## 6. Current Baseline Results

### ACT

Result:

```text
8/20 = 40%
```

Local result path:

```text
/home/qixin/lawm-vt/UniVTAC/eval_result/ACT/lift_bottle/deploy/2026-06-06_18:52:17/
```

Video path:

```text
/home/qixin/lawm-vt/UniVTAC/eval_result/ACT/lift_bottle/deploy/2026-06-06_18:52:17/video/
```

Final log line:

```text
Final Result: 8/20(40.00%) success.
```

### ViTAL

Result:

```text
11/20 = 55%
```

Local result path:

```text
/home/qixin/lawm-vt/UniVTAC/eval_result/ViTAL/lift_bottle/deploy/2026-06-12_18:57:47/
```

Video path:

```text
/home/qixin/lawm-vt/UniVTAC/eval_result/ViTAL/lift_bottle/deploy/2026-06-12_18:57:47/video/
```

Final log line:

```text
Final Result: 11/20(55.00%) success.
```

Interpretation:

- ACT baseline is working but below paper-level ViTAL.
- Reproduced ViTAL improved from old `0%` to `55%`.
- The remaining gap to the paper's reported baseline may come from simulator version differences, local collection distribution, stochastic seeds, checkpoint choice, and the fact that we used 50 local demos rather than exactly the original paper's full training setup.

## 7. New Machine Reproduction Checklist

### Code

```bash
git clone https://github.com/chloeqxq/LaWM-VT.git
cd LaWM-VT/UniVTAC
git lfs install
git lfs pull
```

### Environment

```bash
conda create -n UniVTAC python=3.10 -y
conda activate UniVTAC
conda install -y cmake=3.26
python -m pip install "setuptools==80.9.0"
python -m pip install -r requirements.txt
```

Install IsaacLab separately, normally as a sibling directory:

```text
LaWM-VT/
IsaacLab/
```

Then:

```bash
export ISAACLAB_PATH=/path/to/IsaacLab
export OMNI_KIT_ACCEPT_EULA=YES
```

### Files not included in GitHub

The following are local-only large artifacts and must be copied separately if you want direct eval/retraining without regenerating:

```text
data/lift_bottle/demo/hdf5/
policy/ViTAL/data/lift_bottle-demo-50/
policy/ViTAL/clip_models/lift_bottle-demo-50/
policy/ViTAL/act-ckpt/lift_bottle-demo_0/
eval_result/ACT/lift_bottle/deploy/2026-06-06_18:52:17/
eval_result/ViTAL/lift_bottle/deploy/2026-06-12_18:57:47/
```

If only evaluating ViTAL, the minimum extra files are:

```text
policy/ViTAL/act-ckpt/lift_bottle-demo_0/policy_best.ckpt
policy/ViTAL/act-ckpt/lift_bottle-demo_0/dataset_stats.pkl
policy/ViTAL/act-ckpt/lift_bottle-demo_0/args.json
```

If retraining ViTAL from the reproduced local data, also copy:

```text
data/lift_bottle/demo/hdf5/
policy/ViTAL/data/lift_bottle-demo-50/
policy/ViTAL/clip_models/lift_bottle-demo-50/
```

### Recommended validation order on HPC/RunPod

1. Verify GPU:

```bash
nvidia-smi
```

2. Verify Python packages:

```bash
conda activate UniVTAC
python - <<'PY'
import torch, h5py, numpy
print(torch.__version__, torch.cuda.is_available())
print(h5py.__version__, numpy.__version__)
PY
```

3. Verify Isaac Lab imports:

```bash
python -c "import isaaclab, isaaclab_tasks; print('isaaclab ok')"
```

4. Run a short eval before a long eval:

```bash
python scripts/eval_policy.py lift_bottle demo ViTAL/deploy --total_num 5 --start_seed 1
```

5. Run full eval:

```bash
python scripts/eval_policy.py lift_bottle demo ViTAL/deploy --total_num 20 --start_seed 1
```

### Practical RunPod/HPC notes

- Prefer a persistent volume. Isaac Sim/Lab, assets, raw demos, and checkpoints are too large for ephemeral storage.
- Keep `LaWM-VT/UniVTAC` and `IsaacLab` at sibling paths if possible.
- Set `CUDA_VISIBLE_DEVICES=0` for single-GPU runs.
- Do not run many Isaac eval jobs on the same GPU unless memory is checked.
- If a rollout hangs during reset/pre-move, stop that process and retry with a different seed; then inspect logs for simulator reset issues.
- Keep `policy_best.ckpt`, `dataset_stats.pkl`, eval `log.log`, `metadata.json`, and videos. These are the most important reproducibility artifacts.

## 8. Current GitHub State

As of the handoff, the GitHub repo was recreated/fresh-pushed with:

```text
Repository: https://github.com/chloeqxq/LaWM-VT
Root folder: UniVTAC/
Only commit author/committer: chloeqxq <chloeqxq@users.noreply.github.com>
```

This documentation should be committed with:

```text
docs: add complete setup notes and bug fix summary
```
