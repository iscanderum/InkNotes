# InkNotes training progress

- Updated: 2026-12-05 18:21:03 -05:00 (America/Toronto)
- Status: завершено
- Stage: 4a MusiCorpus
- Epoch: 12 / 12
- Step: finished
- Train loss: 4.283
- Train SER: 81.1%
- Train OMR-NED: 71.3%
- Seen / skipped: train 7892 seen, 674 skipped; val 1766 seen, 0 skipped
- Val SER: 86.6% (best, epoch 1)
- Val OMR-NED: 78.3% (best, epoch 1)
- Seconds per step: —
- ETA: finished
- GPU: 32% , 2047 MiB / 4096 MiB
- Training process: not running

This file is the only training output published from the laptop. Datasets, scans, checkpoints, and weights stay on the machine.

## Completed epochs

Best validation is epoch 1: SER 86.6%, OMR-NED 78.3% (n=1766, skipped 0). Weights: staff_crnn_stage4_best.pt. Last epoch weights: staff_crnn_stage4.pt.

Held-out test: SER 90.1%, OMR-NED 80.7% (n=650, skipped 0).

- baro: SER 96.7%, n=26
- musicorpus: SER 89.7%, n=624

| Epoch | Loss | Train SER | Train OMR-NED | Train n | Train skipped | Val SER | Val OMR-NED | Val n | Val skipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1/12 | 9.828 | 87.8% | 77.4% | 7892 | 674 | 86.6% | 78.3% | 1766 | 0 |
| 2/12 | 7.132 | 84.2% | 74.2% | 7892 | 674 | 89.8% | 83.1% | 1766 | 0 |
| 3/12 | 6.038 | 83.3% | 73.6% | 7892 | 674 | 90.3% | 83.7% | 1766 | 0 |
| 4/12 | 5.404 | 82.8% | 73.2% | 7892 | 674 | 92.4% | 86.8% | 1766 | 0 |
| 5/12 | 5.008 | 82.4% | 72.9% | 7892 | 674 | 94.1% | 89.5% | 1766 | 0 |
| 6/12 | 4.747 | 82.1% | 72.6% | 7892 | 674 | 92.7% | 87.1% | 1766 | 0 |
| 7/12 | 4.570 | 81.9% | 72.3% | 7892 | 674 | 92.8% | 87.3% | 1766 | 0 |
| 8/12 | 4.450 | 81.6% | 72.0% | 7892 | 674 | 95.1% | 91.1% | 1766 | 0 |
| 9/12 | 4.371 | 81.4% | 71.7% | 7892 | 674 | 92.9% | 87.4% | 1766 | 0 |
| 10/12 | 4.321 | 81.2% | 71.4% | 7892 | 674 | 94.7% | 90.4% | 1766 | 0 |
| 11/12 | 4.295 | 81.1% | 71.4% | 7892 | 674 | 95.0% | 90.9% | 1766 | 0 |
| 12/12 | 4.283 | 81.1% | 71.3% | 7892 | 674 | 94.5% | 90.1% | 1766 | 0 |


## Recent log

```
Berceuse, n=1, пропуск 0: SER 144.4% (26/18), OMR-NED 72.0%, угол -6.35°
  пропущено токенов 0, лишних 14, замен 12
  звучащих нот в эталоне 0, в чтении 7. Совпавших звучащих нот нет, поэтому сдвига высоты, длительности или доли нет.
Устройство: cuda, NVIDIA GeForce RTX 3050 Laptop GPU, 4.0 ГБ
оценка по весам [user]\InkNotes\checkpoints\staff_crnn_stage4_best.pt
Исключено многоголосных станов с разметкой по голосам: 1201.
  кэш станов 1/650, новых 0, готовых 1
  кэш станов 200/650, новых 0, готовых 200
  кэш станов 400/650, новых 0, готовых 400
  кэш станов 600/650, новых 0, готовых 600
  кэш станов 650/650, новых 0, готовых 650
Кэш: [user]\InkNotes\data\raw\stage4\prepared\tensor-cache, новых 0, из кэша 650
  тест шаг 1/163
  тест шаг 20/163
  тест шаг 40/163
  тест шаг 60/163
  тест шаг 80/163
  тест шаг 100/163
  тест шаг 120/163
  тест шаг 140/163
  тест шаг 160/163
  тест шаг 163/163
Отложенный тест, станов 650, пропуск 0: SER 90.1%, OMR-NED 80.7%
  baro: SER 96.7%, станов 26
  musicorpus: SER 89.7%, станов 624
страница Berceuse уже есть: [user]\InkNotes\data\raw\stage4\debussy\images\fullpage-0011.jpg
Berceuse, n=1, пропуск 0: SER 144.4% (26/18), OMR-NED 72.0%, угол -6.35°
  пропущено токенов 0, лишних 14, замен 12
  звучащих нот в эталоне 0, в чтении 7. Совпавших звучащих нот нет, поэтому сдвига высоты, длительности или доли нет.
Done. Metrics: [user]\InkNotes\checkpoints\metrics.json
```
