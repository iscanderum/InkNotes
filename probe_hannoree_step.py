"""A few training steps on synthetic batches, to measure GPU memory and step time.

Does not read datasets and does not write checkpoints.
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn

from hannoree.inference import load_checkpoint
from hannoree.model import HanNoReEModel, model_arguments

CKPT = r"D:\InkNotes-data\models\hannoree.pt"


def steps(model, device, vocab_size, batch, seq_len, width, n=3, accum=4):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    criterion = nn.CrossEntropyLoss(ignore_index=2)
    head = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(head, lr=1e-4, eps=1e-7, fused=True)
    opt.zero_grad(set_to_none=True)
    times = []
    for i in range(n * accum):
        images = torch.rand(batch, 3, 96, width, device=device)
        lengths = torch.full((batch,), width, device=device, dtype=torch.long)
        seq = torch.randint(3, vocab_size, (batch, seq_len), device=device)
        bos = torch.zeros(batch, 1, device=device, dtype=torch.long)
        eos = torch.ones(batch, 1, device=device, dtype=torch.long)
        inp = torch.cat([bos, seq], dim=1)
        tgt = torch.cat([seq, eos], dim=1)
        started = time.perf_counter()
        logits = model(images, inp, lengths)
        loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1)) / accum
        loss.backward()
        if (i + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    peak = torch.cuda.max_memory_allocated() / 1024**2
    return peak, sum(times) / len(times)


def main():
    device = torch.device("cuda")
    blob = load_checkpoint(CKPT)
    config = blob["config"]
    vocab = len(blob["vocab"]["token2id"])
    print(f"vocab {vocab} config_model {config['model']}", flush=True)
    kwargs = model_arguments(config["model"])
    kwargs["musvit_bf16"] = True
    kwargs["gradient_checkpointing"] = True
    model = HanNoReEModel(**kwargs)
    model.load_state_dict(blob["model"])
    model.to(device)
    model.backbone.set_trainable(False)
    model.train()
    peak, sec = steps(model, device, vocab, batch=1, seq_len=64, width=1024)
    print(f"frozen batch1 width1024 seq64 peak_MiB {peak:.0f} sec_per_micro {sec:.3f}", flush=True)
    try:
        model.backbone.set_trainable(True)
        peak2, sec2 = steps(model, device, vocab, batch=1, seq_len=64, width=1024, n=2, accum=2)
        print(f"unfrozen+ckpt batch1 peak_MiB {peak2:.0f} sec_per_micro {sec2:.3f}", flush=True)
    except RuntimeError as exc:
        print(f"unfrozen failed: {exc.__class__.__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
