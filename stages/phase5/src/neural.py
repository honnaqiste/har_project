"""CPU reference implementations. Fixed epochs. No validation data in the optimizer."""

from time import perf_counter
import os
import random
import json
import numpy as np
import torch
from torch import nn
from tabm import TabM
from rtdl_revisiting_models import FTTransformer
from data import DATA, matrix, masks, run, state, savepred
from core import balance, standard

SEEDS = (2305, 3305, 4305)


def make(k):
    if k == "MLP":
        return nn.Sequential(
            nn.Linear(561, 192),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(192, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 6),
        )
    if k.startswith("Tab"):
        return TabM.make(n_num_features=561, d_out=6, n_blocks=3, d_block=192, k=8, dropout=0.18)
    return FTTransformer(
        n_cont_features=561,
        cat_cardinalities=[],
        d_out=6,
        n_blocks=1,
        d_block=32,
        attention_n_heads=4,
        attention_dropout=0.1,
        ffn_d_hidden_multiplier=1.5,
        ffn_dropout=0.12,
        residual_dropout=0.0,
        linformer_kv_compression_ratio=0.055,
        linformer_kv_compression_sharing="key-value",
    )


def evaluate(k, seed, x, t, y, w):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    net = make(k)
    ft = k.startswith("FT")
    count = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=0.002 if ft else 0.0015, weight_decay=0.01)
    epochs = 20 if ft else 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00008)

    def forward(b):
        z = net(b, None) if ft else net(b)
        return z if z.ndim == 3 else z[:, None, :]

    losses = []
    for _ in range(epochs):
        net.train()
        loss = 0
        for i in torch.randperm(len(y)).split(128 if ft else 256):
            opt.zero_grad(set_to_none=True)
            z = forward(x[i])
            n = z.shape[1]
            ce = nn.functional.cross_entropy(
                z.flatten(0, 1), y[i].repeat_interleave(n), reduction="none"
            )
            cost = (w[i] * ce.reshape(len(i), n).mean(1)).mean()
            cost.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            loss += cost.item() * len(i)
        sched.step()
        losses.append(loss / len(y))
    net.eval()
    with torch.no_grad():
        p = torch.cat([forward(b).softmax(-1).mean(1) for b in t.split(128)])
    return p.numpy(), dict(n=count, loss=losses)


def fit(args):
    torch.set_num_threads(1)
    track, e, refresh = args
    group = os.getenv("NN_GROUP", "deep")
    path = state(track, e, group)
    if path.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    out, logs = {}, {}
    for k in ["FT"] if group == "ft" else ["MLP", "TabM", "TabMRot"]:
        r = 1 + int(k.endswith("Rot"))
        x = X[tr]
        if r == 2:
            x = np.vstack((x, np.load(DATA / f"{track}_augment.npy")[np.where(tr)[0]]))
        a, t = [torch.tensor(v, dtype=torch.float32) for v in standard(x, X[va])]
        yy, gg = np.tile(y[tr], r), np.tile(g[tr], r)
        w = torch.tensor(balance(yy, gg), dtype=torch.float32)
        yy = torch.tensor(yy, dtype=torch.long)
        for seed in SEEDS:
            tag = k + str(seed)
            start = perf_counter()
            out[tag], logs[tag] = evaluate(k, seed, a, t, yy, w)
            print(track, e, tag, round(perf_counter() - start, 2), flush=True)
        out[k] = np.mean([out[k + str(s)] for s in SEEDS], axis=0)
    path.with_suffix(".json").write_text(json.dumps(logs))
    savepred(path, va, out)


if __name__ == "__main__":
    run(fit)
