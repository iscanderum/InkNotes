# InkNotes training progress

- Updated: 2026-11-30 10:21:03 -05:00 (America/Toronto)
- Stage: 3 PrIMuS
- Epoch: 3 / 25 (in progress)
- Step: about 9855 batches per epoch
- Train loss: 0.078
- Train SER: 1.9%
- Train OMR-NED: 1.3%
- Seen / skipped: 78839 seen, 1 skipped; val 4398 seen, 0 skipped
- Val SER: 1.7%
- Val OMR-NED: 1.2%
- Seconds per step: 0.079 (latest finished epoch wall time, validation included, / train batches)
- ETA: about 4 h 59 min for the remaining epochs at the latest epoch's pace
- GPU: 23% , 259 MiB / 4096 MiB
- Training process: running

This file is the only training output published from the laptop. Datasets, scans, checkpoints, and weights stay on the machine.

## Completed epochs

The log line has no timer. Times below are from the best-weight file: created when epoch 1 was saved, rewritten when a later epoch improved validation.

| Epoch | Loss | Train SER | Train OMR-NED | Seen | Skipped | Val SER | Val OMR-NED | Val seen | Ended | Wall time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1/25 | 0.353 | 8.1% | 5.8% | 78839 | 1 | 2.2% | 1.6% | 4398 | 2026-11-30 09:50:07 | 39 min from process start, including image unpack |
| 2/25 | 0.078 | 1.9% | 1.3% | 78839 | 1 | 1.7% | 1.2% | 4398 | 2026-11-30 10:03:08 | 13 min after the previous checkpoint |


## Recent log

```
Requirement already satisfied: sympy==1.13.1 in .\.venv\Lib\site-packages (from torch) (1.13.1)
Requirement already satisfied: mpmath<1.4,>=1.1.0 in .\.venv\Lib\site-packages (from sympy==1.13.1->torch) (1.3.0)
Requirement already satisfied: MarkupSafe>=2.0 in .\.venv\Lib\site-packages (from jinja2->torch) (3.0.3)
Requirement already satisfied: pillow in .\.venv\Lib\site-packages (13.0.0)
Requirement already satisfied: numpy in .\.venv\Lib\site-packages (2.5.5)
Requirement already satisfied: pyarrow in .\.venv\Lib\site-packages (26.0.1)
Requirement already satisfied: opencv-python-headless in .\.venv\Lib\site-packages (5.1.0.95)
torch 2.6.0+cu124
torch.version.cuda 12.4
GPU: NVIDIA GeForce RTX 3050 Laptop GPU, 4.0 GB
No finished stage-3 weights. This computer will download PrIMuS and train stage 3, then stage 4a.
Log: [user]\InkNotes\checkpoints\logs\stage4-train.log
Heartbeat: [user]\InkNotes\checkpoints\progress.json
уже есть [user]\InkNotes\data\raw\primus\primus.tgz
Устройство: NVIDIA GeForce RTX 3050 Laptop GPU (cuda), пачка 32, воркеры 6, AMP True
станов: учёба 78840, проверка 4398, тест 4440, знаков в словаре 755
продолжаю с эпохи 3, проверка SER 1.7%, файл staff_crnn_latest.pt
ОЗУ 31.3 ГБ, свободно 16.9 ГБ. Кладём предобработанные станы в память, 8 ГБ оставляем свободными.
  предобработка 1/87678
  предобработка 10000/87678
  предобработка 20000/87678
  предобработка 30000/87678
  предобработка 40000/87678
  предобработка 50000/87678
  предобработка 60000/87678
  предобработка 70000/87678
  предобработка 80000/87678
  предобработка 87678/87678
Кэш ОЗУ: 87678 станов, 3.12 ГБ uint8, не влезло 0, 323 с
Свободно ОЗУ после кэша: 15.9 ГБ
```
