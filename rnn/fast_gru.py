"""A faster recurrence for many small GRUs at once, each with its own weights (the students).

Same equations as PyTorch's GRU (gates r, z, n):
    gh_t = U h_(t-1) + c
    r_t = sigmoid(gi_r + gh_r),  z_t = sigmoid(gi_z + gh_z),  n_t = tanh(gi_n + r_t * gh_n)
    h_t = (1 - z_t) * n_t + z_t * h_(t-1),   h_0 = 0
where gi_t = W x_t + b is computed outside. The backward pass through time is written out by hand, so the gradient
of each network's U is formed once, after the loop, instead of on every trial. check() compares it with PyTorch's own
gradients.
"""
import torch


class BatchedGRU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gi, U, c):
        # gi: B x T x 3H (input part, bias included); U: B x 3H x H; c: B x 3H
        B, T, G = gi.shape
        H = G // 3
        h = gi.new_zeros(B, H)
        hs = gi.new_empty(B, T, H)
        hp = gi.new_empty(B, T, H)
        rs, zs, ns, ghn = (gi.new_empty(B, T, H) for _ in range(4))
        for t in range(T):
            hp[:, t] = h
            gh = torch.baddbmm(c[..., None], U, h[..., None])[..., 0]
            g = gi[:, t]
            r = torch.sigmoid(g[:, :H] + gh[:, :H])
            z = torch.sigmoid(g[:, H:2 * H] + gh[:, H:2 * H])
            n = torch.tanh(g[:, 2 * H:] + r * gh[:, 2 * H:])
            h = n + z * (h - n)
            hs[:, t], rs[:, t], zs[:, t], ns[:, t], ghn[:, t] = h, r, z, n, gh[:, 2 * H:]
        ctx.save_for_backward(U, hp, rs, zs, ns, ghn)
        return hs

    @staticmethod
    def backward(ctx, dhs):
        U, hp, rs, zs, ns, ghn = ctx.saved_tensors
        B, T, H = hp.shape
        Ut = U.transpose(1, 2)
        dgi = dhs.new_empty(B, T, 3 * H)
        dh = dhs.new_zeros(B, H)
        for t in range(T - 1, -1, -1):
            d = dhs[:, t] + dh
            r, z, n = rs[:, t], zs[:, t], ns[:, t]
            da_n = d * (1 - z) * (1 - n * n)
            da_z = d * (hp[:, t] - n) * z * (1 - z)
            da_r = da_n * ghn[:, t] * r * (1 - r)
            dgi[:, t, :H], dgi[:, t, H:2 * H], dgi[:, t, 2 * H:] = da_r, da_z, da_n
            dgh = torch.cat([da_r, da_z, da_n * r], dim=1)
            dh = d * z + torch.bmm(Ut, dgh[..., None])[..., 0]
        dgh_all = dgi.clone()
        dgh_all[:, :, 2 * H:] = dgi[:, :, 2 * H:] * rs
        dU = torch.bmm(dgh_all.transpose(1, 2), hp)          # B x 3H x H, once
        dc = dgh_all.sum(1)
        return dgi, dU, dc


def reference(gi, U, c):
    """The same recurrence with PyTorch's automatic gradients (for the check)."""
    B, T, G = gi.shape
    H = G // 3
    h = gi.new_zeros(B, H)
    out = []
    for t in range(T):
        gh = torch.bmm(U, h[..., None])[..., 0] + c
        g = gi[:, t]
        r = torch.sigmoid(g[:, :H] + gh[:, :H])
        z = torch.sigmoid(g[:, H:2 * H] + gh[:, H:2 * H])
        n = torch.tanh(g[:, 2 * H:] + r * gh[:, 2 * H:])
        h = (1 - z) * n + z * h
        out.append(h)
    return torch.stack(out, 1)


def check():
    """Gradients of the hand-written pass against PyTorch's, and against torch.nn.GRU's forward pass."""
    torch.manual_seed(0)
    B, T, H = 5, 7, 3
    gi = torch.randn(B, T, 3 * H, dtype=torch.double, requires_grad=True)
    U = torch.randn(B, 3 * H, H, dtype=torch.double, requires_grad=True)
    c = torch.randn(B, 3 * H, dtype=torch.double, requires_grad=True)
    ok = torch.autograd.gradcheck(BatchedGRU.apply, (gi, U, c))
    w = torch.randn(B, T, H, dtype=torch.double)
    g1 = torch.autograd.grad((BatchedGRU.apply(gi, U, c) * w).sum(), (gi, U, c))
    g2 = torch.autograd.grad((reference(gi, U, c) * w).sum(), (gi, U, c))
    err = max(float((a - b).abs().max()) for a, b in zip(g1, g2))
    # forward against torch.nn.GRU for one network
    gru = torch.nn.GRU(4, H, batch_first=True).double()
    x = torch.randn(1, T, 4, dtype=torch.double)
    gi1 = (x @ gru.weight_ih_l0.T + gru.bias_ih_l0)
    ours = BatchedGRU.apply(gi1, gru.weight_hh_l0[None], gru.bias_hh_l0[None])
    theirs, _ = gru(x)
    err_fwd = float((ours - theirs).abs().max())
    return ok, err, err_fwd


if __name__ == "__main__":
    print("gradcheck, max gradient difference, max difference from torch.nn.GRU:", check())
