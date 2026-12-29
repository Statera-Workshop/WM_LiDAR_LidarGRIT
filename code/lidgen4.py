"""lidgen4.py - generative models of LiDAR scans, first-pass check (S-train).

    python p4/lidgen4.py --model lidargen      # lidargen lidargrit lidar_dm
Data: data/p4_scene.npz (KITTI object scans) as range images 32 x 256 of the front view (inverse range + mask).
Metric: Frechet distance between generated and real val scans on 64 features of a fixed random convolution network (local structure of
range and mask, standardised with the val scans); lower is better. It is not the FID / MMD protocol of the papers. Reference: images
whose pixels are drawn independently from the train scans (right marginals, no structure). Pass: loss decreased and distance below it.
Compact re-implementations of the main idea of each paper, not the authors' code.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed

NOTES = {
    "lidargen": "LiDARGen (Zyrianov et al. 2022): score network on range images, annealed Langevin sampling. Workshop: 100 noise levels, "
                "3 steps each",
    "lidargrit": "LidarGRIT (Haghighi et al. 2024): VQ-VAE with a separate ray-drop mask, masked token transformer with iterative decoding "
                 "of the latent grid. Workshop: 8 x 64 tokens, 512 codes",
    "lidar_dm": "LiDAR-DM (Zyrianov et al. 2024): latent diffusion of the scene, then ray casting. Workshop: static scenes, latent of a "
                "range autoencoder without map conditioning; no object actors",
}
H, W = 32, 256


def rng_img(p):
    r = p.norm(dim=-1)
    el, az = torch.asin((p[..., 2] / r.clamp_min(0.5)).clamp(-1, 1)), torch.atan2(p[..., 1], p[..., 0].clamp_min(0.01))
    i, j = ((0.05 - el) / 0.47 * H).long(), ((az + 0.785) / 1.57 * W).long()
    ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
    k = (torch.arange(len(p), device=p.device)[:, None] * H * W + i * W + j)[ok]
    g = torch.full((len(p) * H * W,), 1e3, device=p.device).scatter_reduce(0, k, r[ok], "amin").view(-1, 1, H, W)
    m = (g < 900).float()
    return torch.cat([torch.where(m > 0, 1 - 2 * torch.log2(g.clamp(1, 60)) / np.log2(60), torch.zeros_like(g)), m * 2 - 1], 1)


def clean(x):
    """generated image -> valid image (mask thresholded, range zero where dropped)"""
    m = (x[:, 1:] > 0).float()
    return torch.cat([x[:, :1].clamp(-1, 1) * m, m * 2 - 1], 1)


def cb(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, padding_mode="replicate"), nn.GroupNorm(8, o), nn.SiLU())


class Res(nn.Module):
    def __init__(self, i, o, t):
        super().__init__()
        self.a, self.b, self.t, self.s = cb(i, o), cb(o, o), nn.Linear(t, o), nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, t):
        return self.b(self.a(x) + self.t(t)[:, :, None, None]) + self.s(x)


class UNet(nn.Module):
    """noise / score network"""
    def __init__(self, c, ch=(64, 128, 192), down=((2, 2), (2, 2))):
        super().__init__()
        self.te = nn.Sequential(nn.Linear(64, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU())
        self.i = nn.Conv2d(c + 1, ch[0], 3, 1, 1)
        self.d = nn.ModuleList([Res(a, b, 256) for a, b in zip((ch[0],) + ch, ch)])
        self.d2 = nn.ModuleList([Res(b, b, 256) for b in ch])
        self.m, self.at, self.n = Res(ch[-1], ch[-1], 256), nn.MultiheadAttention(ch[-1], 4, batch_first=True), nn.GroupNorm(8, ch[-1])
        self.u = nn.ModuleList([Res(2 * b + (0 if n == len(ch) - 1 else ch[n + 1] - b), b, 256) for n, b in enumerate(ch)])
        self.o, self.dn = nn.Sequential(cb(ch[0], ch[0]), nn.Conv2d(ch[0], c, 3, 1, 1)), down
        nn.init.zeros_(self.o[-1].weight)

    def forward(self, x, t):
        f = torch.exp(-torch.arange(32, device=x.device) / 32 * 9.2)
        e = self.te(torch.cat([(t[:, None] * f).sin(), (t[:, None] * f).cos()], 1))
        row = torch.linspace(-1, 1, x.shape[2], device=x.device)[None, None, :, None].expand(len(x), 1, -1, x.shape[3])
        h, hs = self.i(torch.cat([x, row], 1)), []
        for n, (a, b) in enumerate(zip(self.d, self.d2)):
            h = b(a(h, e), e)
            hs.append(h)
            if n < len(self.dn):
                h = F.avg_pool2d(h, self.dn[n])
        h = self.m(h, e)
        k = F.avg_pool2d(self.n(h), 2) if h[0, 0].numel() > 600 else self.n(h)
        s = k.flatten(2).transpose(1, 2)
        s = self.at(s, s, s, need_weights=False)[0].transpose(1, 2).reshape(k.shape)
        h = h + (F.interpolate(s, size=h.shape[-2:], mode="nearest") if s.shape != h.shape else s)
        for n in range(len(self.u) - 1, -1, -1):
            if n < len(self.dn):
                h = F.interpolate(h, size=hs[n].shape[-2:], mode="nearest")
            h = self.u[n](torch.cat([h, hs[n]], 1), e)
        return self.o(h).float()


class AE(nn.Module):
    """range autoencoder, latent [c, 8, 64]; vq: 512 codes"""
    def __init__(self, c=32, vq=False):
        super().__init__()
        self.e = nn.Sequential(cb(2, 64), cb(64, 96, 2), cb(96, 128, 2), cb(128, 128), nn.Conv2d(128, c, 1))
        self.d = nn.Sequential(cb(c, 128), cb(128, 128), nn.Upsample(scale_factor=2), cb(128, 96), nn.Upsample(scale_factor=2), cb(96, 64),
                               nn.Conv2d(64, 2, 3, 1, 1))
        self.vq = vq
        if vq:
            self.register_buffer("cb", torch.randn(512, c))
            self.register_buffer("n", torch.ones(512))
            self.register_buffer("s", self.cb.clone())

    @torch.autocast("cuda", enabled=False)
    def quant(self, z):
        z = z.float()
        q = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1]).float()
        k = torch.cdist(q, self.cb).argmin(1)
        if self.training:
            with torch.no_grad():
                o = F.one_hot(k, 512).float()
                self.n.mul_(0.99).add_(o.sum(0), alpha=0.01)
                self.s.mul_(0.99).add_(o.T @ q, alpha=0.01)
                self.cb.copy_(self.s / self.n.clamp_min(1e-3)[:, None])
                dead = self.n < 0.05
                if dead.any():
                    r = q[torch.randint(len(q), (int(dead.sum()),), device=q.device)]
                    self.cb[dead], self.s[dead], self.n[dead] = r, r, 1.0
        e = self.cb[k].view(z.shape[0], *z.shape[2:], -1).permute(0, 3, 1, 2)
        return z + (e - z).detach(), F.mse_loss(z.float(), e.detach()), k.view(len(z), -1)

    def dec(self, z):
        return self.d(z).float()


def rec_loss(o, x):
    m = (x[:, 1] > 0).float()
    return ((o[:, 0] - x[:, 0]).abs() * m).sum() / m.sum().clamp_min(1) * 4 + F.binary_cross_entropy_with_logits(o[:, 1] * 4, m)


class GRIT(nn.Module):
    def __init__(self, n, d=384):
        super().__init__()
        self.e, self.p = nn.Embedding(513, d), nn.Parameter(torch.randn(1, n, d) * 0.02)
        self.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 6, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True), 8)
        self.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 512))

    def forward(self, k):
        return self.o(self.t(self.e(k) + self.p)).float()


def frechet(a, b):
    """Frechet distance of two feature sets"""
    ma, mb, ca, cb_ = a.mean(0), b.mean(0), torch.cov(a.T), torch.cov(b.T)
    ev = torch.linalg.eigvals(ca @ cb_)
    return ((ma - mb) ** 2).sum().item() + (ca.trace() + cb_.trace()).item() - 2 * ev.real.clamp_min(0).sqrt().sum().item()


def feats(x, seed_=777):
    """fixed random convolution network: 64 features of local structure"""
    g = torch.Generator().manual_seed(seed_)
    h, i = x.double(), 2
    for o in (32, 64, 64):
        w = torch.randn(o, i, 3, 3, generator=g).to(x.device).double()
        w = w - w.mean((2, 3), keepdim=True) * 0.5
        h, i = F.avg_pool2d(F.relu(F.conv2d(h, w / w.flatten(1).norm(dim=1)[:, None, None, None], padding=1)), 2), o
    return h.mean((2, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-min", type=float, default=240)
    a = ap.parse_args()
    run, m = make_run(f"lgen4_{a.model}", "P4_LIDGEN", "S-train", a.max_min), a.model

    def go():
        s = seed()
        rng, dev = np.random.default_rng(s), torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp, z = dev.type == "cuda", np.load(DATA / "p4_scene.npz")
        X, V = (torch.cat([rng_img(torch.from_numpy(z[k][i:i + 64]).to(dev).float() / 100) for i in range(0, len(z[k]), 64)])
                for k in ("x_train", "x_val"))
        n = len(V)
        g = torch.Generator(device=dev).manual_seed(777)
        r = torch.randint(len(X), (n, H, W), device=dev, generator=g)
        ii, jj = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
        ind = X[r, :, ii, jj].permute(0, 3, 1, 2)                                                       # reference (a)
        fv = feats(V)
        mu, sd = fv.mean(0), fv.std(0).clamp_min(1e-6)
        fd = lambda x: frechet((feats(x) - mu) / sd, (fv - mu) / sd)                                      # noqa: E731
        ref, real = fd(ind), fd(X[torch.randperm(len(X), device=dev, generator=g)[:n]])
        ae_steps = 0 if m == "lidargen" else a.steps // 3
        batch = lambda: X[torch.from_numpy(rng.integers(len(X), size=a.bs)).to(dev)]                       # noqa: E731

        def flip(x):
            return torch.where(torch.rand(len(x), 1, 1, 1, device=dev) < 0.5, x.flip(-1), x)

        def opt_for(net, st, lr):
            o = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.01)
            return o, torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=st + 1, pct_start=0.05)

        def upd(o, sc, loss, net):
            o.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            o.step()
            sc.step()
        ae, note = None, ""
        if ae_steps:
            ae = AE(32 if m == "lidargrit" else 8, m == "lidargrit").to(dev)
            o, sc = opt_for(ae, ae_steps, 1e-3)
            for step in range(ae_steps):
                x = flip(batch())
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    h = ae.e(x)
                    q, cm = ae.quant(h)[:2] if ae.vq else (h, 1e-3 * (h ** 2).mean())
                    loss = rec_loss(ae.dec(q), x) + 0.25 * cm
                upd(o, sc, loss, ae)
                if step % 25 == 0:
                    run.log(step, loss_ae=loss.item())
            ae.eval().requires_grad_(False)
        st = a.steps - ae_steps
        ema = None
        if m == "lidargrit":
            with torch.no_grad():
                K = torch.cat([ae.quant(ae.e(x))[2] for y in (X, X.flip(-1)) for x in y.split(64)])
            net = GRIT(K.shape[1]).to(dev)
        else:
            net = UNet(2 if m == "lidargen" else 8, down=((2, 4), (2, 4)) if m == "lidargen" else ((2, 2), (2, 2))).to(dev)
            if m == "lidar_dm":
                with torch.no_grad():
                    Zt = torch.cat([ae.e(x) for y in (X, X.flip(-1)) for x in y.split(64)]).float()
                zs = Zt.std()
                Zt = Zt / zs
        import copy
        ema = copy.deepcopy(net).eval().requires_grad_(False)
        o, sc = opt_for(net, st, 3e-4)
        sig = torch.logspace(np.log10(20.0), np.log10(0.02), 100, device=dev)
        ab = torch.cos((torch.arange(1000, device=dev) / 1000 + 0.008) / 1.008 * np.pi / 2) ** 2
        for step in range(st):
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                if m == "lidargrit":
                    k = K[torch.from_numpy(rng.integers(len(K), size=a.bs)).to(dev)]
                    u = torch.cos(torch.rand(a.bs, 1, device=dev) * np.pi / 2)
                    mk = torch.rand(k.shape, device=dev) < u.clamp_min(0.02)
                    if not mk.any():
                        mk[:, 0] = True
                    loss = F.cross_entropy(net(torch.where(mk, torch.full_like(k, 512), k))[mk], k[mk], label_smoothing=0.1)
                elif m == "lidargen":                                                                       # denoising score matching
                    x, t = flip(batch()), torch.randint(100, (a.bs,), device=dev)
                    sg = sig[t][:, None, None, None]
                    e = torch.randn_like(x)
                    loss = F.mse_loss(net((x + sg * e) / (1 + sg ** 2).sqrt(), t.float() * 10), e)
                else:
                    x, t = Zt[torch.from_numpy(rng.integers(len(Zt), size=a.bs)).to(dev)], torch.randint(1000, (a.bs,), device=dev)
                    e, al = torch.randn_like(x), ab[t][:, None, None, None]
                    loss = F.mse_loss(net(al.sqrt() * x + (1 - al).sqrt() * e, t.float()), e)
            upd(o, sc, loss, net)
            with torch.no_grad():
                for p, q in zip(ema.state_dict().values(), net.state_dict().values()):
                    p.mul_(0.999 if step > 2000 else 0.95).add_(q, alpha=0.001 if step > 2000 else 0.05) if p.is_floating_point() else p.copy_(q)
            if step % 25 == 0:
                run.log(ae_steps + step, loss=loss.item())
            if run.out_of_time():
                break

        @torch.no_grad()
        def sample(b):
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                if m == "lidargrit":
                    k = torch.full((b, K.shape[1]), 512, device=dev)
                    for i in range(12):
                        p = (ema(k)).softmax(-1)
                        c = torch.multinomial(p.flatten(0, 1), 1).view(b, -1)
                        cf = p.gather(2, c[..., None])[..., 0].clamp_min(1e-9).log() + 4.5 * (1 - (i + 1) / 12) * \
                            -torch.log(-torch.log(torch.rand_like(p[..., 0]).clamp(1e-9, 1 - 1e-7)))
                        fx = k < 512
                        c, cf = torch.where(fx, k, c), torch.where(fx, torch.full_like(cf, 1e9), cf)
                        left = int(np.cos((i + 1) / 12 * np.pi / 2) * k.shape[1])
                        if left:
                            c.scatter_(1, cf.topk(left, dim=1, largest=False).indices, 512)
                        k = c
                    return clean(ae.dec(ae.cb[k.clamp_max(511)].view(b, H // 4, W // 4, -1).permute(0, 3, 1, 2)))
                if m == "lidargen":                                                                       # annealed Langevin dynamics
                    x = torch.randn(b, 2, H, W, device=dev) * sig[0]
                    for t in range(100):
                        for q in range(3):
                            sc_ = -ema(x / (1 + sig[t] ** 2).sqrt(), torch.full((b,), t * 10.0, device=dev)) / sig[t]
                            al = 0.15 * sig[t] ** 2
                            x = x + al * sc_ + (2 * al).sqrt() * torch.randn_like(x)
                    e = ema(x / (1 + sig[-1] ** 2).sqrt(), torch.full((b,), 990.0, device=dev))
                    return clean(x - sig[-1] * e)
                x = torch.randn(b, *Zt.shape[1:], device=dev)
                ts = torch.linspace(980, 0, 100, device=dev).long()
                for i, t in enumerate(ts):                                                                 # DDIM, eta 1
                    e, al = ema(x, torch.full((b,), float(t), device=dev)), ab[t]
                    an = ab[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=dev)
                    x0 = ((x - (1 - al).sqrt() * e) / al.sqrt()).clamp(-6, 6)
                    e = (x - al.sqrt() * x0) / (1 - al).sqrt()
                    sg = ((1 - an) / (1 - al) * (1 - al / an)).clamp_min(0).sqrt()
                    x = an.sqrt() * x0 + (1 - an - sg ** 2).clamp_min(0).sqrt() * e + sg * torch.randn_like(x)
                return clean(ae.dec(x * zs))
        out = torch.cat([sample(min(64, n - i)) for i in range(0, n, 64)])
        val = fd(out)
        near = torch.stack([((X - o_) ** 2).flatten(1).mean(1).min() for o_ in out[:64]]).mean().item()
        near_v = torch.stack([((X - o_) ** 2).flatten(1).mean(1).min() for o_ in V[:64]]).mean().item()
        np.savez_compressed(run.dir / "samples.npz", samples=out[:16].cpu().numpy())
        if ae is not None:
            with torch.no_grad():
                q = torch.cat([ae.dec(ae.quant(ae.e(x))[0] if ae.vq else ae.e(x)) for x in V.split(64)])
            note = f"; autoencoder alone {fd(clean(q)):.3f}"
        conv = loss_decreased(run)
        ok = conv and val < ref
        return finish(run, "pass" if ok else "fail", "converged, closer to real scans than independent pixels" if ok else
                      ("no loss decrease" if not conv else "not closer to real scans than independent pixels"),
                      "Frechet distance to val scans, random-network features (lower is better)", round(val, 4), round(ref, 4),
                      f"{NOTES[m]}; other real scans {real:.3f}{note}; nearest train scan MSE {near:.3f} (real val scans {near_v:.3f}, a much "
                      f"smaller value would mean copies); {a.steps} steps, {n} samples{gpu_note()}")
    guarded(run, NOTES[m], go)


if __name__ == "__main__":
    main()
