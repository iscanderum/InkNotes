# InkNotes training progress

- Updated: 2026-11-30 16:09:50 -05:00 (America/Toronto)
- Stage: 3 PrIMuS
- Epoch: 26 / 25 (in progress)
- Step: about 9855 batches per epoch
- Train loss: 0.036
- Train SER: 1.0%
- Train OMR-NED: 0.7%
- Seen / skipped: 78839 seen, 1 skipped; val 4398 seen, 0 skipped
- Val SER: 1.5%
- Val OMR-NED: 1.0%
- Seconds per step: 1.071 (latest finished epoch wall time, validation included, / train batches)
- ETA: about 0 s for the remaining epochs at the latest epoch's pace
- GPU: 0% , 678 MiB / 4096 MiB
- Training process: running

This file is the only training output published from the laptop. Datasets, scans, checkpoints, and weights stay on the machine.

## Completed epochs

The log line has no timer. Times below are from the best-weight file: created when epoch 1 was saved, rewritten when a later epoch improved validation.

| Epoch | Loss | Train SER | Train OMR-NED | Seen | Skipped | Val SER | Val OMR-NED | Val seen | Ended | Wall time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1/25 | 0.353 | 8.1% | 5.8% | 78839 | 1 | 2.2% | 1.6% | 4398 | 2026-11-30 09:50:07 | 39 min from process start, including image unpack |
| 2/25 | 0.078 | 1.9% | 1.3% | 78839 | 1 | 1.7% | 1.2% | 4398 | — | — |
| 3/25 | 0.059 | 1.5% | 1.0% | 78839 | 1 | 1.6% | 1.1% | 4398 | — | — |
| 4/25 | 0.048 | 1.2% | 0.8% | 78839 | 1 | 1.5% | 1.0% | 4398 | — | — |
| 5/25 | 0.041 | 1.1% | 0.7% | 78839 | 1 | 1.4% | 0.9% | 4398 | — | — |
| 6/25 | 0.039 | 1.1% | 0.7% | 78839 | 1 | 1.3% | 0.9% | 4398 | — | — |
| 7/25 | 0.036 | 1.0% | 0.7% | 78839 | 1 | 1.4% | 0.9% | 4398 | — | — |
| 8/25 | 0.033 | 0.9% | 0.6% | 78839 | 1 | 1.4% | 0.9% | 4398 | — | — |
| 9/25 | 0.032 | 0.9% | 0.6% | 78839 | 1 | 1.3% | 0.9% | 4398 | — | — |
| 10/25 | 0.031 | 0.9% | 0.6% | 78839 | 1 | 1.3% | 0.9% | 4398 | — | — |
| 11/25 | 0.030 | 0.9% | 0.6% | 78839 | 1 | 1.3% | 0.9% | 4398 | — | — |
| 12/25 | 0.029 | 0.9% | 0.6% | 78839 | 1 | 1.4% | 0.9% | 4398 | — | — |
| 13/25 | 0.029 | 0.9% | 0.6% | 78839 | 1 | 1.4% | 0.9% | 4398 | — | — |
| 14/25 | 0.029 | 0.9% | 0.6% | 78839 | 1 | 1.4% | 0.9% | 4398 | — | — |
| 15/25 | 0.029 | 0.9% | 0.6% | 78839 | 1 | 1.4% | 0.9% | 4398 | — | — |
| 16/25 | 0.029 | 0.9% | 0.6% | 78839 | 1 | 1.3% | 0.9% | 4398 | — | — |
| 17/25 | 0.029 | 0.9% | 0.6% | 78839 | 1 | 1.4% | 1.0% | 4398 | — | — |
| 18/25 | 0.029 | 0.9% | 0.6% | 78839 | 1 | 1.5% | 1.0% | 4398 | — | — |
| 19/25 | 0.031 | 0.9% | 0.6% | 78839 | 1 | 1.5% | 1.0% | 4398 | — | — |
| 20/25 | 0.031 | 0.9% | 0.6% | 78839 | 1 | 1.4% | 0.9% | 4398 | — | — |
| 21/25 | 0.032 | 0.9% | 0.6% | 78839 | 1 | 1.5% | 1.0% | 4398 | — | — |
| 22/25 | 0.032 | 0.9% | 0.6% | 78839 | 1 | 1.4% | 1.0% | 4398 | — | — |
| 23/25 | 0.034 | 1.0% | 0.6% | 78839 | 1 | 1.5% | 1.0% | 4398 | — | — |
| 24/25 | 0.035 | 1.0% | 0.7% | 78839 | 1 | 1.5% | 1.0% | 4398 | — | — |
| 25/25 | 0.036 | 1.0% | 0.7% | 78839 | 1 | 1.5% | 1.0% | 4398 | 2026-11-30 12:46:00 | 2 h 55 min after the previous checkpoint |


## Recent log

```
GPU: NVIDIA GeForce RTX 3050 Laptop GPU, 4.0 GB
No finished stage-3 weights. This computer will download PrIMuS and train stage 3, then stage 4a.
Log: [user]\InkNotes\checkpoints\logs\stage4-train.log
Heartbeat: [user]\InkNotes\checkpoints\progress.json
уже есть [user]\InkNotes\data\raw\primus\primus.tgz
Устройство: NVIDIA GeForce RTX 3050 Laptop GPU (cuda), пачка 8
станов: учёба 78840, проверка 4398, тест 4440, знаков в словаре 755
продолжаю с эпохи 5, проверка SER 1.5%
эпоха 5/25  loss 0.041  учёба SER 1.1% OMR-NED 0.7% (78839, пропуск 1)  проверка SER 1.4% OMR-NED 0.9% (4398, пропуск 0)
эпоха 6/25  loss 0.039  учёба SER 1.1% OMR-NED 0.7% (78839, пропуск 1)  проверка SER 1.3% OMR-NED 0.9% (4398, пропуск 0)
эпоха 7/25  loss 0.036  учёба SER 1.0% OMR-NED 0.7% (78839, пропуск 1)  проверка SER 1.4% OMR-NED 0.9% (4398, пропуск 0)
эпоха 8/25  loss 0.033  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.4% OMR-NED 0.9% (4398, пропуск 0)
эпоха 9/25  loss 0.032  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.3% OMR-NED 0.9% (4398, пропуск 0)
эпоха 10/25  loss 0.031  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.3% OMR-NED 0.9% (4398, пропуск 0)
эпоха 11/25  loss 0.030  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.3% OMR-NED 0.9% (4398, пропуск 0)
эпоха 12/25  loss 0.029  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.4% OMR-NED 0.9% (4398, пропуск 0)
эпоха 13/25  loss 0.029  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.4% OMR-NED 0.9% (4398, пропуск 0)
эпоха 14/25  loss 0.029  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.4% OMR-NED 0.9% (4398, пропуск 0)
эпоха 15/25  loss 0.029  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.4% OMR-NED 0.9% (4398, пропуск 0)
эпоха 16/25  loss 0.029  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.3% OMR-NED 0.9% (4398, пропуск 0)
эпоха 17/25  loss 0.029  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.4% OMR-NED 1.0% (4398, пропуск 0)
эпоха 18/25  loss 0.029  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.5% OMR-NED 1.0% (4398, пропуск 0)
эпоха 19/25  loss 0.031  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.5% OMR-NED 1.0% (4398, пропуск 0)
эпоха 20/25  loss 0.031  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.4% OMR-NED 0.9% (4398, пропуск 0)
эпоха 21/25  loss 0.032  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.5% OMR-NED 1.0% (4398, пропуск 0)
эпоха 22/25  loss 0.032  учёба SER 0.9% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.4% OMR-NED 1.0% (4398, пропуск 0)
эпоха 23/25  loss 0.034  учёба SER 1.0% OMR-NED 0.6% (78839, пропуск 1)  проверка SER 1.5% OMR-NED 1.0% (4398, пропуск 0)
эпоха 24/25  loss 0.035  учёба SER 1.0% OMR-NED 0.7% (78839, пропуск 1)  проверка SER 1.5% OMR-NED 1.0% (4398, пропуск 0)
эпоха 25/25  loss 0.036  учёба SER 1.0% OMR-NED 0.7% (78839, пропуск 1)  проверка SER 1.5% OMR-NED 1.0% (4398, пропуск 0)
лучшая проверка SER 1.3%, файл [user]\InkNotes\checkpoints\staff_crnn.pt
```
