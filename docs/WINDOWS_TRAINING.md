# Stage 4a on Windows

For an RTX 3050 Laptop GPU (4 GB), a Ryzen 7 5700U, and 32 GB of RAM. The same trainer is used on Colab; this script only changes where the files go and refuses to run without CUDA.

Update the NVIDIA driver before the first run. A driver from 2021 cannot load the CUDA 12.4 PyTorch wheel. `nvidia-smi` can still succeed on that old driver. The script stops if `torch.cuda.is_available()` is false, and it does not fall back to a CPU training run.

## Commands

From a new clone:

```
git clone --branch cursor/inknotes-training-fixes-1ce8 --single-branch https://github.com/iscanderum/InkNotes.git
cd InkNotes
```

Copy the stage-3 best file to `checkpoints\staff_crnn.pt`. That file is the best validation snapshot from stage 3. It stores `val_ser` and does not store an epoch number. If a previous Colab run already wrote `staff_crnn_stage4.pt` or `staff_crnn_stage4_step.pt`, copy those into `checkpoints\` instead and the script resumes them. Those weights are not in git, and the script does not download them from a GitHub release.

Then:

```
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\train_windows.ps1
```

That one script creates `.venv`, installs the PyTorch cu124 wheel (cu121 if cu124 is not published), checks CUDA, downloads MusiCorpus, prepares the manuscripts, caches staff tensors, trains 12 epochs, and evaluates. Run the same command again after a crash or a reboot. It skips a finished download, skips prepare when MusiCorpus is already in `summary.json`, and continues from the latest checkpoint.

## What the 4 GB setting is

The trainer reads the GPU memory and, under 6 GB, uses:

- AMP fp16, with the CTC loss in fp32
- microbatch 4
- gradient accumulation 4
- a width budget of 8192, so a wide staff is not padded up to the width of a narrow one
- 4 DataLoader workers

Do not set `INKNOTES_BATCH` unless a step reports that the card ran out of memory. A lower batch still resumes from the last checkpoint.

## Where files go

All of this is gitignored.

| Path | What |
| --- | --- |
| `data\raw\stage4\musicorpus\musicorpus_v1.0.zip` | MusiCorpus, 15096020798 bytes, sha256 `fb511d2e3f57baaf91a67912131263fe6c047f3cffd260cd9a2f1d5d11881da1` |
| `data\raw\stage4\prepared\` | Staff images, `samples.jsonl`, tensor cache |
| `checkpoints\staff_crnn_stage4.pt` | Latest finished epoch, including AdamW, the scheduler, and RNG |
| `checkpoints\staff_crnn_stage4_step.pt` | Mid-epoch checkpoint, every 100 optimizer steps |
| `checkpoints\staff_crnn_stage4_best.pt` | Best validation weights, separate from the latest epoch |
| `checkpoints\logs\stage4-train.log` | Same lines as the console |
| `checkpoints\progress.json` | Heartbeat about every 2 minutes: epoch, step, loss, UTC time |
| `checkpoints\metrics.json` | Test SER with `n` and `skipped`, plus the Berceuse crop |

The MusiCorpus download prints its size as it goes. LINDAT does not honor HTTP Range: a dropped transfer is started over rather than appended, then the size and sha256 are checked. Other downloads resume when the server accepts Range.

Delete `data\raw\stage4\prepared\summary.json` if you need to rebuild the staff images.

## Time

These are estimates, not timings from a 3050. On a 4-core CPU with no GPU, eight cached steps at batch 4 took 0.045–0.069 s each (mean 0.056 s) on staves 443–1747 pixels wide. A full epoch at that rate is a bit over two minutes of step time before validation. The 3050 runs the same microbatch of 4 with the heavy work on the GPU, but a batch that small does not fill the card. Expect about 2–6 minutes per epoch after the tensor cache exists, so 12 epochs are roughly half an hour to a bit over an hour. Building the cache and reading MusiCorpus are one-time and depend on the disk. The 14.1 GB download depends on the link. The console prints seconds per step, so the first epoch replaces this estimate.
