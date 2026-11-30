"""Paper 3: small recurrent networks as models of IGT choices (registration Q19, steps 1-5).

Every network reads one person's session a trial at a time. On trial t it gets x_t: the deck chosen on trial t - 1
(four indicators) and that trial's win / 100 and loss / 100 (zeros on trial 1). It updates its state h_t from x_t and
h_(t-1), starting from h_0 = 0, and gives one score per deck; p(deck) = softmax(scores). Trial 1 is never scored.

The update is PyTorch's gated recurrent unit (GRU), gates in PyTorch's order (r, z, n):
    r_t = sigmoid(W_r x_t + U_r h_(t-1) + b_r)
    z_t = sigmoid(W_z x_t + U_z h_(t-1) + b_z)
    n_t = tanh(W_n x_t + b_n + r_t * (U_n h_(t-1) + c_n))
    h_t = (1 - z_t) * n_t + z_t * h_(t-1)

Student types (11): plain GRUs with 1, 2, 3, 4, 8, 12 or 20 units; a diagonal network (4 units, deck i scored by
beta_i h_i + b_i); deck-wise networks (each deck has its own state of k = 1, 2 or 3 units, all decks updated by one
shared GRU from (deck i chosen on t - 1, win / 100, loss / 100), deck i scored by w . h_i + b_i).
Teacher: a plain 50-unit GRU, with or without a code for each person (8 learned numbers, an extra input every trial).

Training (Ji-An et al.'s human-task settings): Adam, learning rate 0.005, every sequence in one batch; loss =
cross-entropy + 1e-5 x the sum of the absolute recurrent weights (U_r, U_z, U_n); stop when the validation loss has not
improved for 200 epochs (at most 10,000) and keep the weights with the best validation loss; three starts, seeds fixed
here, the start with the best validation loss kept. The validation loss of each epoch is measured on the weights
before that epoch's update, from the same forward pass.

Students of one type are trained together, each person with their own weights: every weight has a leading
dimension (start x person), and since the loss is a sum over networks and Adam works weight by weight, each network
trains exactly as it would alone. Each keeps its own best weights; training stops when no network has improved for
200 epochs. Each person keeps the start with their best validation loss.
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

from fast_gru import BatchedGRU, reference

N_TRIALS = 100
LR = 0.005
L1 = 1e-5
PATIENCE = 200
MAX_EPOCHS = 10_000
N_STARTS = 3

# The 11 student types: (name, kind, units); dynamical variables = units (plain), 4 (diagonal), 4 x units (deck-wise)
STUDENT_TYPES = [("plain1", "plain", 1), ("plain2", "plain", 2), ("plain3", "plain", 3), ("plain4", "plain", 4),
                 ("plain8", "plain", 8), ("plain12", "plain", 12), ("plain20", "plain", 20),
                 ("diagonal4", "diagonal", 4),
                 ("deckwise1", "deckwise", 1), ("deckwise2", "deckwise", 2), ("deckwise3", "deckwise", 3)]


def n_dynamical(kind, units):
    return 4 * units if kind == "deckwise" else units


# ---------------------------------------------------------------------------------------------------------- folds
def trial_folds():
    """Fold of each trial 1-100 (paper 2): fold f holds trials f, f + 10, ..., f + 90; trial 1 is in no fold (0)."""
    t = np.arange(1, N_TRIALS + 1)
    fold = (t - 1) % 10 + 1
    fold[0] = 0
    return fold


def round_masks(f):
    """Round f (1-10): fold f is scored, fold f + 1 (fold 1 after 10) stops training, the other eight are trained on."""
    fold = trial_folds()
    v = f % 10 + 1
    test = fold == f
    val = fold == v
    train = (fold > 0) & ~test & ~val
    return train, val, test


# ---------------------------------------------------------------------------------------------------------- inputs
def make_inputs(choice, win, loss):
    """choice, win, loss: people x 100 (choice 1-4, outcomes in dollars, losses negative).
    Returns x (people x 100 x 6) and the deck-wise inputs (people x 100 x 4 x 3)."""
    n = choice.shape[0]
    x = np.zeros((n, N_TRIALS, 6), np.float32)
    x[:, 1:, :4] = np.eye(4, dtype=np.float32)[choice[:, :-1] - 1]
    x[:, 1:, 4] = win[:, :-1] / 100
    x[:, 1:, 5] = loss[:, :-1] / 100
    xd = np.zeros((n, N_TRIALS, 4, 3), np.float32)
    xd[..., 0] = x[:, :, :4]
    xd[..., 1] = x[:, :, None, 4]
    xd[..., 2] = x[:, :, None, 5]
    return torch.from_numpy(x), torch.from_numpy(xd)


# ---------------------------------------------------------------------------------------------------------- teacher
class Teacher(nn.Module):
    def __init__(self, n_people, codes, hidden=50):
        super().__init__()
        self.codes = nn.Embedding(n_people, 8) if codes else None
        self.gru = nn.GRU(6 + (8 if codes else 0), hidden, batch_first=True)
        self.out = nn.Linear(hidden, 4)

    def forward(self, x, people):
        if self.codes is not None:
            x = torch.cat([x, self.codes(people)[:, None, :].expand(-1, x.shape[1], -1)], dim=-1)
        h, _ = self.gru(x)
        return self.out(h)

    def l1(self):
        return self.gru.weight_hh_l0.abs().sum()


def masked_ce(logits, target, mask):
    """Mean cross-entropy of the actual choices (target 0-3) over the trials in mask."""
    lp = torch.log_softmax(logits, -1).gather(-1, target[..., None])[..., 0]
    return -(lp * mask).sum() / mask.sum()


def train_teacher(x, choice0, people, train, val, codes, seed):
    """One start of the teacher. Returns (best validation loss, epochs run, logits from the best weights)."""
    torch.manual_seed(seed)
    net = Teacher(x.shape[0], codes)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    tr = torch.from_numpy(np.broadcast_to(train, choice0.shape).astype(np.float32))
    va = torch.from_numpy(np.broadcast_to(val, choice0.shape).astype(np.float32))
    best, best_state, since, epoch = math.inf, None, 0, 0
    while epoch < MAX_EPOCHS and since < PATIENCE:
        logits = net(x, people)
        with torch.no_grad():
            v = masked_ce(logits, choice0, va).item()
        if not math.isfinite(v):
            break
        if v < best:
            best, since = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            since += 1
        loss = masked_ce(logits, choice0, tr) + L1 * net.l1()
        opt.zero_grad()
        loss.backward()
        opt.step()
        epoch += 1
    net.load_state_dict(best_state)
    with torch.no_grad():
        return best, epoch, net(x, people)


# ---------------------------------------------------------------------------------------------------------- students
class Students(nn.Module):
    """B independent networks of one type (B = starts x people), each with its own weights."""

    def __init__(self, kind, units, B, gen):
        super().__init__()
        self.kind, self.H = kind, units
        n_in = 3 if kind == "deckwise" else 6
        k = 1 / math.sqrt(units)

        def u(bound, *shape):                       # PyTorch's default GRU / Linear initialization
            return nn.Parameter((torch.rand(*shape, generator=gen) * 2 - 1) * bound)
        H = units
        self.W_ih, self.W_hh = u(k, B, 3 * H, n_in), u(k, B, 3 * H, H)
        self.b_ih, self.b_hh = u(k, B, 3 * H), u(k, B, 3 * H)
        if kind == "plain":
            self.W_o, self.b_o = u(k, B, 4, H), u(k, B, 4)
        elif kind == "diagonal":
            assert H == 4
            self.beta, self.b_o = u(1.0, B, 4), u(1.0, B, 4)
        else:
            self.w_o, self.b_o = u(k, B, H), u(1.0, B, 4)

    def forward(self, x):
        # The recurrence itself runs in fast_gru.BatchedGRU (same equations, gradients written out by hand)
        H, B, T = self.H, x.shape[0], x.shape[1]
        if self.kind == "deckwise":                 # x: B x T x 4 x 3; the 4 decks share their person's GRU
            gi = torch.einsum("bgi,btdi->bdtg", self.W_ih, x) + self.b_ih[:, None, None, :]
            hs = BatchedGRU.apply(gi.reshape(B * 4, T, 3 * H), self.W_hh.repeat_interleave(4, dim=0),
                                  self.b_hh.repeat_interleave(4, dim=0))
            hs = hs.view(B, 4, T, H)                 # B x 4 x T x H
            return torch.einsum("bh,bdth->btd", self.w_o, hs) + self.b_o[:, None, :]
        gi = torch.einsum("bgi,bti->btg", self.W_ih, x) + self.b_ih[:, None, :]
        hs = BatchedGRU.apply(gi, self.W_hh, self.b_hh)   # B x T x H
        if self.kind == "plain":
            return torch.einsum("bkh,bth->btk", self.W_o, hs) + self.b_o[:, None, :]
        return self.beta[:, None, :] * hs + self.b_o[:, None, :]

    def l1(self):
        return self.W_hh.abs().sum(dim=(1, 2))      # one value per network


def soft_ce(logits, q, mask):
    """Per network: mean over the trials in mask of the cross-entropy between the teacher's probabilities q and the
    student's. logits, q: B x T x 4; mask: T. Returns B values."""
    lp = torch.log_softmax(logits, -1)
    per_trial = -(q * lp).sum(-1)                   # B x T
    return (per_trial * mask).sum(-1) / mask.sum()


def train_students(kind, units, x_in, q, train, val, n_people, seed):
    """Students of one type for every person, three starts each, trained to match the teacher's probabilities q
    (people x 100 x 4) on each person's training trials and stopped on the same measure in the validation fold.
    Returns log-probabilities (people x 100 x 4) from each person's best start, and the epochs run."""
    gen = torch.Generator().manual_seed(seed)
    B = N_STARTS * n_people
    net = Students(kind, units, B, gen)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    xb = x_in.repeat((N_STARTS,) + (1,) * (x_in.dim() - 1))
    qb = q.repeat(N_STARTS, 1, 1)
    tr = torch.from_numpy(train.astype(np.float32))
    va = torch.from_numpy(val.astype(np.float32))
    best = torch.full((B,), math.inf)
    best_state = {k: t.detach().clone() for k, t in net.named_parameters()}
    last_better = torch.zeros(B, dtype=torch.long)    # epoch of each network's last improvement (reported only)
    since, epoch = 0, 0
    while epoch < MAX_EPOCHS and since < PATIENCE:
        logits = net(xb)
        with torch.no_grad():
            v = soft_ce(logits, qb, va)
            v = torch.where(torch.isfinite(v), v, torch.full_like(v, math.inf))
            better = v < best
            if better.any():
                best = torch.where(better, v, best)
                last_better[better] = epoch
                for k, t in net.named_parameters():
                    best_state[k][better] = t.detach()[better]
                since = 0
            else:
                since += 1
        loss = (soft_ce(logits, qb, tr) + L1 * net.l1()).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        epoch += 1
    with torch.no_grad():
        for k, t in net.named_parameters():
            t.copy_(best_state[k])
        lp = torch.log_softmax(net(xb), -1)          # B x T x 4
    best = best.view(N_STARTS, n_people)
    pick = best.argmin(0)                            # each person's best start
    lp = lp.view(N_STARTS, n_people, N_TRIALS, 4)[pick, torch.arange(n_people)]
    failed = int((~torch.isfinite(best.min(0).values)).sum())
    # How late the kept networks were still improving: the share whose last improvement came after epoch 2,000, 5,000
    # and 9,800 (that is, those that would not have stopped earlier on their own)
    kept_last = last_better.view(N_STARTS, n_people)[pick, torch.arange(n_people)].float()
    late = {k: float((kept_last > k).float().mean()) for k in (2000, 5000, 9800)}
    return lp, epoch, failed, late


# ---------------------------------------------------------------------------------------------------------- one round
def run_round(f, x, xd, choice, set_seed, log=print, cache=None, only=None):
    """Step 5 for round f on one data set. Returns a dict of results for this round. With cache (a path prefix), the
    teacher and each student type are saved as they finish and reloaded on a rerun, so a stopped round resumes.
    With only (a list of type names), only those types are trained in this run (others are loaded if saved); if any
    type is then still missing, returns None, and a later run finishes the round."""
    n = choice.shape[0]
    train, val, test = round_masks(f)
    choice0 = torch.from_numpy(choice - 1).long()
    people = torch.arange(n)
    out = {"round": f}
    import os
    import pickle

    def cached(tag, fn):
        path = f"{cache}_{tag}.pkl" if cache else None
        if path and os.path.exists(path):
            with open(path, "rb") as fh:
                return pickle.load(fh)
        value = fn()
        if path:
            with open(path + ".part", "wb") as fh:
                pickle.dump(value, fh)
            os.replace(path + ".part", path)
        return value

    # Teacher: with and without person codes, three starts each; the lowest validation loss is used
    def teacher():
        t0, best, info = time.time(), None, {}
        for codes in (False, True):
            for s in range(N_STARTS):
                seed = set_seed * 100_000 + f * 1000 + (100 if codes else 0) + s
                v, ep, logits = train_teacher(x, choice0, people, train, val, codes, seed)
                info[f"teacher_val_codes{int(codes)}_start{s}"] = v
                info[f"teacher_epochs_codes{int(codes)}_start{s}"] = ep
                log(f"    teacher codes={int(codes)} start {s}: epochs {ep:5d}  validation loss {v:.4f}"
                    f"  ({time.time() - t0:.0f} s so far)")
                if best is None or v < best[0]:
                    best = (v, codes, torch.log_softmax(logits, -1).numpy())
        info.update(teacher_codes=best[1], teacher_val=best[0], teacher_lp=best[2])
        return info
    tinfo = cached("teacher", teacher)
    out.update(tinfo)
    q = torch.from_numpy(tinfo["teacher_lp"]).exp()
    log(f"  round {f}: teacher codes={tinfo['teacher_codes']} val={tinfo['teacher_val']:.4f}")

    # Students: every type, every person
    out["student_lp"] = {}
    missing = False
    for i, (name, kind, units) in enumerate(STUDENT_TYPES):
        if only is not None and name not in only and not (cache and os.path.exists(f"{cache}_{name}.pkl")):
            missing = True
            continue

        def student():
            t0 = time.time()
            x_in = xd if kind == "deckwise" else x
            lp, ep, failed, late = train_students(kind, units, x_in, q, train, val, n,
                                                  set_seed * 100_000 + 50_000 + f * 100 + i)
            return {"lp": lp.numpy(), "epochs": ep, "failed": failed, "seconds": time.time() - t0, "late": late}
        r = cached(name, student)
        out[f"late_{name}"] = r.get("late")
        lp = torch.from_numpy(r["lp"])
        out["student_lp"][name] = r["lp"]
        val_score = float(lp.gather(-1, choice0[..., None])[..., 0][:, torch.from_numpy(val)].sum())
        out[f"val_score_{name}"] = val_score
        out[f"epochs_{name}"] = r["epochs"]
        out[f"failed_{name}"] = r["failed"]
        late = r.get("late") or {}
        late_txt = "  still improving after 2k/5k/9.8k: " + "/".join(f"{late[k]:.2f}" for k in sorted(late)) if late else ""
        log(f"    {name:10s} epochs {r['epochs']:5d}  validation log-prob {val_score:9.2f}  failed {r['failed']}"
            f"  ({r['seconds']:.0f} s){late_txt}")
    if missing:
        log(f"  round {f}: partial (some types not trained yet)")
        return None
    scores = [out[f"val_score_{name}"] for name, _, _ in STUDENT_TYPES]
    out["chosen_type"] = STUDENT_TYPES[int(np.argmax(scores))][0]
    log(f"  round {f}: chosen type {out['chosen_type']}")
    return out
