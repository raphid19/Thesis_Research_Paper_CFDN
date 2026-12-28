"""Training code for the noise-consistency study (YOLO26s, Ultralytics 8.4.51).

Runs:
  plain        noise augmentation only (R1, R2) or clean fine-tune (A0, noise_p = 0)
  consistency  noise augmentation + clean-to-noisy feature consistency at CONFIG['layers'] (R3, R4, R5)

Nothing here is used at inference: the saved model is a stock YOLO26s.
"""
import json, math, os, shutil, time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.data.augment import Albumentations, LetterBox
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.torch_utils import strip_optimizer, unwrap_model

# Filled in by train_run() from the run's nc_config.json; read by the classes below.
CONFIG = {}

DIAG_LAYERS = [2, 4, 6, 10, 16, 19, 22]
GRAD_LAYERS = [6, 16]


def _log(rec):
    p = CONFIG.get("log_path")
    if p:
        with open(p, "a") as f:
            f.write(json.dumps(rec) + "\n")


# ----------------------------------------------------------------------------- training noise (GPU, per batch)
def _at_full_res(noise_fn, x, S):
    """Makes noise as if added to the original photo (long side S px), then shrinks it to the network size with
    bilinear resizing, which matches OpenCV's INTER_LINEAR used by Ultralytics and by our test pipeline."""
    H, W = x.shape[-2:]
    if S <= max(H, W):                       # photo was not shrunk: noise goes straight on
        return noise_fn(x)
    big = (round(H * S / max(H, W)), round(W * S / max(H, W)))
    xb = F.interpolate(x[None], size=big, mode="bilinear", align_corners=False)[0]
    return F.interpolate(noise_fn(xb)[None], size=(H, W), mode="bilinear", align_corners=False)[0]


def add_train_noise(img, gen, p, full_size=None):
    """img: (B,3,H,W) float in [0,1]. Returns noisy copy and a bool mask of noised images.
    Half of the noised images get Gaussian noise (sigma 5-50 of 255), half Poisson-Gaussian camera noise
    (peak 12-60 photons for white, read noise sigma 2-10 of 255; Poisson part drawn as a Gaussian with the same
    brightness-dependent variance). full_size[i] = long side of the original photo: the noise is made at that
    size and shrunk, like test noise, so a given sigma means the same thing in training and testing."""
    B, dev = img.shape[0], img.device
    mask = torch.rand(B, generator=gen, device=dev) < p
    if not mask.any():
        return img, mask
    out = img.clone()
    kind = torch.rand(B, generator=gen, device=dev) < 0.5
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen, device=dev)
    sig = u(5, 50) / 255
    peak, read = u(12, 60), u(2, 10) / 255
    for i in torch.nonzero(mask).flatten().tolist():
        x = img[i].float()
        if kind[i]:
            fn = lambda z, s=float(sig[i]): s * torch.randn(z.shape, generator=gen, device=dev)
        else:
            fn = lambda z, pk=float(peak[i]), r=float(read[i]): (
                torch.sqrt(z.clamp_min(0) / pk)) * torch.randn(z.shape, generator=gen, device=dev) \
                + r * torch.randn(z.shape, generator=gen, device=dev)
        S = int(full_size[i]) if full_size is not None else 0
        n = x + _at_full_res(fn, x, S)
        out[i] = (torch.round(n.clamp(0, 1) * 255) / 255).to(img.dtype)
    return out, mask


# ----------------------------------------------------------------------------- model with the training-only loss
class NCModel(DetectionModel):
    """Stock YOLO26 DetectionModel; only loss() adds the consistency term during training."""

    def _grab(self, layers, store):
        return [self.model[i].register_forward_hook(lambda m, a, o, i=i: store.__setitem__(i, o)) for i in layers]

    def loss(self, batch, preds=None):
        cfg = CONFIG
        training = self.training and cfg.get("mode") in ("plain", "consistency")
        use_c = training and cfg["mode"] == "consistency" and batch.get("nc_mask") is not None and bool(batch["nc_mask"].any())
        layers = cfg.get("layers", [])
        noisy = {}
        hs = self._grab(layers, noisy) if use_c else []
        try:
            total, items = super().loss(batch, preds)
        finally:
            for h in hs:
                h.remove()
        if not training:
            return total, items
        it = getattr(self, "_it", 0)
        self._it = it + 1
        crit = self.criterion
        o2m = float(getattr(crit, "o2m", 1.0))
        rec = {"type": "iter", "epoch": getattr(self, "_epoch", -1), "it": it, "o2m": round(o2m, 5),
               "det": float(total.detach().sum()), "box": float(items[0]), "cls": float(items[1])}
        aux = None
        if use_c:
            m = batch["nc_mask"]
            clean = {}
            hs = self._grab(layers, clean)
            bns = [b for b in self.modules() if isinstance(b, torch.nn.modules.batchnorm._BatchNorm)]
            moms = [b.momentum for b in bns]
            try:
                for b in bns:
                    b.momentum = 0.0          # batch statistics, but running statistics left untouched
                with torch.no_grad():
                    self.predict(batch["img_clean"])
            finally:
                for b, mo in zip(bns, moms):
                    b.momentum = mo
                for h in hs:
                    h.remove()
            terms = []
            for i in layers:
                a = F.normalize(noisy[i][m].float(), dim=1)
                b_ = F.normalize(clean[i][m].float(), dim=1)
                terms.append((1 - (a * b_).sum(1)).mean())
            lc = torch.stack(terms).mean()
            lam = cfg["lam"] * (o2m / 0.8 if cfg.get("weighting") == "o2m" else 1.0)
            aux = lam * lc * batch["img"].shape[0]
            rec.update(cons=float(lc.detach()), lam_eff=round(lam, 6), aux=float(aux.detach()))
        grads = bool(cfg.get("log_every")) and it % cfg["log_every"] == 0
        if grads:
            rec.update(self._grad_stats(total.sum(), aux))
        if grads or it % 50 == 0:
            rec["t"] = round(time.time(), 3)
            if torch.cuda.is_available():
                rec["mem_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
            _log(rec)
        if aux is not None:
            total = torch.cat([total, aux.view(1)])
        return total, items

    def _grad_stats(self, det, aux):
        out = {}
        for L in GRAD_LAYERS:
            ps = [p for p in self.model[L].parameters() if p.requires_grad]
            gd = torch.autograd.grad(det, ps, retain_graph=True, allow_unused=True)
            vd = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(gd, ps)]).float()
            out[f"g_det_L{L}"] = float(vd.norm())
            if aux is not None:
                ga = torch.autograd.grad(aux, ps, retain_graph=True, allow_unused=True)
                va = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(ga, ps)]).float()
                out[f"g_cons_L{L}"] = float(va.norm())
                out[f"cos_L{L}"] = float(F.cosine_similarity(vd, va, dim=0)) if va.norm() > 0 and vd.norm() > 0 else 0.0
        return out


# ----------------------------------------------------------------------------- feature diagnostics on dev images
def _shift_stats(D, P):
    e = D.pow(2).sum()
    if e == 0:
        return None
    ch = D.pow(2).sum((1, 2))
    Z = D - D.mean((1, 2), keepdim=True)
    den = Z.pow(2).mean().clamp_min(1e-12)
    lag = 0.5 * ((Z[:, :, 1:] * Z[:, :, :-1]).mean() + (Z[:, 1:] * Z[:, :-1]).mean()) / den
    return dict(delta=float(e.sqrt() / P.norm()), neighbour_corr=float(lag),
                channel_spread=float(ch.sum() ** 2 / ch.pow(2).sum() / len(ch)), feat_std=float(P.std()))


def run_diagnostics(model, probe, device):
    """probe: list of uint8 HxWx3 BGR images already letterboxed to 640. Noise from ncs_eval.corrupt."""
    from ncs_eval import corrupt
    conds = [("gauss", 25), ("poisson", 25), ("sp", 0.05)]
    net = deepcopy(unwrap_model(model)).float().to(device).eval()
    feats = {}
    hs = [net.model[i].register_forward_hook(lambda m, a, o, i=i: feats.__setitem__(i, o.detach())) for i in DIAG_LAYERS]
    acc = {}
    with torch.no_grad():
        for k, img in enumerate(probe):
            batch = [img] + [corrupt(img, c, v, f"probe{k}") for c, v in conds]
            x = torch.from_numpy(np.ascontiguousarray(np.stack(batch)[..., ::-1].transpose(0, 3, 1, 2))).to(device).float() / 255
            net(x)
            for L in DIAG_LAYERS:
                F_ = feats[L]
                for j, (c, v) in enumerate(conds):
                    s = _shift_stats(F_[j + 1] - F_[0], F_[0])
                    if s:
                        for key, val in s.items():
                            acc.setdefault((L, f"{c}_{v}", key), []).append(val)
    for h in hs:
        h.remove()
    del net
    out = {}
    for (L, c, key), vals in acc.items():
        out[f"L{L}|{c}|{key}"] = round(float(np.mean(vals)), 5)
    return out


# ----------------------------------------------------------------------------- trainer
class NCTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = NCModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        n_off = 0
        for t in getattr(getattr(ds, "transforms", None), "transforms", []):
            if isinstance(t, Albumentations):
                t.transform, n_off = None, n_off + 1
        if mode == "train":
            print(f"[ncs] Albumentations switched off in {n_off} place(s); blur stays an unseen test type.")
        return ds

    def save_model(self):
        """Checkpoints hold a plain DetectionModel, so they load anywhere without this file."""
        m = unwrap_model(self.ema.ema)
        cls = m.__class__
        m.__class__ = DetectionModel
        try:
            return super().save_model()
        finally:
            m.__class__ = cls

    def _build_train_pipeline(self):
        exp = CONFIG.get("expected_batch")
        if exp and self.batch_size != exp:
            raise RuntimeError(f"[ncs] Batch would change from {exp} to {self.batch_size} (out of GPU memory). "
                               f"Stopped on purpose: rerun ALL runs with a smaller batch so they stay comparable.")
        return super()._build_train_pipeline()

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        p = CONFIG.get("noise_p", 0.0)
        if p > 0:
            k = getattr(self, "_nc_batch", 0)
            self._nc_batch = k + 1
            gen = torch.Generator(device=batch["img"].device)
            gen.manual_seed(int(CONFIG["noise_seed"]) * 1_000_003 + int(self.epoch) * 100_003 + k)
            full = [max(int(v) for v in sh) for sh in batch["ori_shape"]]
            noisy, mask = add_train_noise(batch["img"], gen, p, full_size=full)
            if CONFIG.get("mode") == "consistency":
                batch["img_clean"] = batch["img"]
            batch["img"], batch["nc_mask"] = noisy, mask
        return batch


# ----------------------------------------------------------------------------- callbacks
def _cb_epoch_start(tr):
    tr._nc_batch = 0
    unwrap_model(tr.model)._epoch = tr.epoch
    tr._nc_t0 = time.time()


def _cb_batch_end(tr):
    n = CONFIG.get("stop_after_iters")
    if n and getattr(unwrap_model(tr.model), "_it", 0) >= n:
        tr.stop = True


class SimulatedDisconnect(RuntimeError):
    pass


def _cb_fit_epoch_end(tr):
    e = tr.epoch
    done = getattr(tr, "_nc_logged", set())
    if e in done:              # Ultralytics calls this once more after validating best.pt at the very end
        return
    tr._nc_logged = done | {e}
    rec = {"type": "epoch", "epoch": e, "o2m": round(float(getattr(unwrap_model(tr.model).criterion, "o2m", 1.0)), 5),
           "lr": {k: round(float(v), 8) for k, v in (tr.lr or {}).items()},
           "train_loss": [round(float(x), 5) for x in (tr.tloss if tr.tloss is not None else [])],
           "dev": {k: round(float(v), 5) for k, v in (tr.metrics or {}).items() if isinstance(v, (int, float))},
           "epoch_seconds": round(time.time() - getattr(tr, "_nc_t0", time.time()), 1)}
    probe = CONFIG.get("_probe")
    if probe and not CONFIG.get("skip_diag"):
        t0 = time.time()
        rec["diag"] = run_diagnostics(tr.ema.ema, probe, tr.device)
        rec["diag_seconds"] = round(time.time() - t0, 1)
    _log(rec)
    cut = CONFIG.get("simulate_disconnect_after_epoch")
    if cut and e + 1 >= cut:
        raise SimulatedDisconnect(f"test: session cut after epoch {e + 1}")


def _cb_model_save(tr):
    if not CONFIG.get("save_epoch_copies", True):
        return
    d = Path(tr.save_dir) / "epochs"
    d.mkdir(exist_ok=True)
    strip_optimizer(tr.last, str(d / f"epoch{tr.epoch + 1:03d}.pt"))


def _load_probe(dev_dir, n=100, seed=0):
    files = sorted(Path(dev_dir).glob("*.jpg"))
    rng = np.random.default_rng(seed)
    pick = [files[i] for i in rng.choice(len(files), min(n, len(files)), replace=False)]
    import cv2
    lb = LetterBox((640, 640), auto=False, scaleup=False)
    return [lb(image=cv2.imread(str(f))) for f in pick]


# ----------------------------------------------------------------------------- launcher
RUN_DEFAULTS = dict(imgsz=640, optimizer="SGD", lr0=0.001, lrf=0.1, momentum=0.937, weight_decay=0.0005,
                    warmup_epochs=1.0, warmup_bias_lr=0.001, mosaic=0.0, close_mosaic=0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
                    deterministic=True, amp=True, workers=2, patience=1000, plots=False, val=True,
                    save_period=-1, exist_ok=True, cache=False)


def train_run(name, project, data_yaml, start_weights=None, mode="plain", layers=(), lam=0.0, weighting="fixed",
              noise_p=0.5, noise_seed=1, seed=1, epochs=10, batch=16, resume=False, probe_dir=None,
              log_every=200, extra=None, nc_extra=None):
    """Start or resume one run. All settings are written to <project>/<name>/nc_config.json on the first start
    and read back from it on resume, so a resumed run cannot silently change."""
    run_dir = Path(project) / name
    cfg_path = run_dir / "nc_config.json"
    last = run_dir / "weights" / "last.pt"
    if resume:
        if not last.exists():
            raise FileNotFoundError(f"No {last} to resume from.")
        saved = json.loads(cfg_path.read_text())
    else:
        if last.exists():
            raise FileExistsError(f"{run_dir} already has a checkpoint. Use resume=True, or a new name.")
        run_dir.mkdir(parents=True, exist_ok=True)
        saved = dict(name=name, mode=mode, layers=list(layers), lam=float(lam), weighting=weighting,
                     noise_p=float(noise_p), noise_seed=int(noise_seed), seed=int(seed), epochs=int(epochs),
                     batch=int(batch), start_weights=str(start_weights), data_yaml=str(data_yaml),
                     log_every=int(log_every), overrides={**RUN_DEFAULTS, **(extra or {})},
                     created=time.strftime("%Y-%m-%d %H:%M:%S"))
        cfg_path.write_text(json.dumps(saved, indent=1))
    CONFIG.clear()
    CONFIG.update(saved)
    CONFIG.update(expected_batch=saved["batch"], log_path=str(run_dir / "log.jsonl"))
    CONFIG.update(nc_extra or {})
    CONFIG["_probe"] = _load_probe(probe_dir) if probe_dir and not CONFIG.get("skip_diag") else None
    _log({"type": "session", "resume": bool(resume), "time": time.strftime("%Y-%m-%d %H:%M:%S")})

    cbs = {"on_train_epoch_start": _cb_epoch_start, "on_train_batch_end": _cb_batch_end,
           "on_fit_epoch_end": _cb_fit_epoch_end, "on_model_save": _cb_model_save}
    if resume:
        model = YOLO(str(last))
        for k, f in cbs.items():
            model.add_callback(k, f)
        o = saved["overrides"]
        model.train(resume=True, trainer=NCTrainer, batch=saved["batch"], workers=o["workers"], imgsz=o["imgsz"])
    else:
        model = YOLO(str(saved["start_weights"]))
        for k, f in cbs.items():
            model.add_callback(k, f)
        o = saved["overrides"]
        model.train(trainer=NCTrainer, data=saved["data_yaml"], epochs=saved["epochs"], batch=saved["batch"],
                    seed=saved["seed"], project=str(project), name=name, **o)
    return run_dir


def read_log(run_dir, kind=None):
    p = Path(run_dir) / "log.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return [r for r in rows if kind is None or r.get("type") == kind]


# ----------------------------------------------------------------------------- clean copy of the start weights
def make_start_weights(src, dst, test_image=None):
    """Copies the weights of a checkpoint (which may need the old project code to unpickle) into a plain YOLO26s
    checkpoint, checks that both give the same output, and refuses to overwrite dst."""
    from ultralytics.utils import __version__
    if Path(dst).exists():
        print(f"Already made: {dst}")
        return dst
    ck = torch.load(src, map_location="cpu", weights_only=False)
    old = (ck.get("ema") or ck.get("model")).float().eval()
    for m in old.modules():
        m._forward_hooks.clear()
        m._forward_pre_hooks.clear()
    new = DetectionModel(deepcopy(old.yaml), nc=old.model[-1].nc, verbose=False).float().eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Weights do not fit a stock YOLO26s: missing {missing[:5]}, unexpected {unexpected[:5]}")
    new.names, new.stride, new.args = getattr(old, "names", {0: "face"}), old.stride, {}
    det_o, det_n = old.model[-1], new.model[-1]
    assert getattr(det_n, "end2end", False), "start model lacks the NMS-free head"
    x = torch.rand(1, 3, 640, 640) if test_image is None else test_image
    with torch.no_grad():
        yo, po = old(x)
        yn, pn = new(x)
    diff = max(float((yo - yn).abs().max()), float((po["one2many"]["scores"] - pn["one2many"]["scores"]).abs().max()))
    if diff > 1e-4:
        raise RuntimeError(f"Copied model gives different outputs (max diff {diff}).")
    torch.save({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "version": __version__, "model": deepcopy(new).half(),
                "ema": None, "train_args": {}, "source": str(src)}, dst)
    print(f"Plain start weights written: {dst}  (max output difference {diff:.2e}, nc={new.model[-1].nc}, "
          f"parameters {sum(p.numel() for p in new.parameters()):,})")
    return dst


# ----------------------------------------------------------------------------- check: training noise vs. test noise
def noise_match_report(paths, conds=(("gauss", 10), ("gauss", 25), ("gauss", 50), ("poisson", 60), ("poisson", 25), ("poisson", 12)),
                       device="cpu"):
    """For real photos: the noise that reaches the network (letterboxed 640 image minus its clean version) in the
    test pipeline vs. the training noise at the same setting, made the new way (at full size, then shrunk) and the
    old way (straight onto the 640 image). Reports noise std in grey levels and neighbour correlation (graininess),
    measured on the photo area only (not the grey padding)."""
    import cv2
    from ncs_eval import corrupt
    lb = LetterBox((640, 640), auto=False, scaleup=False)
    stats = {}
    for k, pth in enumerate(paths):
        img = cv2.imread(str(pth))
        h0, w0 = img.shape[:2]
        r = min(640 / h0, 640 / w0, 1.0)
        h, w = round(h0 * r), round(w0 * r)
        top, left = round((640 - h) / 2 - 0.1), round((640 - w) / 2 - 0.1)
        clean = lb(image=img).astype(np.float32)
        x = torch.from_numpy(np.ascontiguousarray(clean[..., ::-1].transpose(2, 0, 1)) / 255).float().to(device)
        for kind, v in conds:
            test = lb(image=corrupt(img, kind, v, f"check{k}")).astype(np.float32)
            res = {"test": (test - clean)[top:top + h, left:left + w]}
            gen = torch.Generator(device=device).manual_seed(k)
            fn = (lambda z: (v / 255) * torch.randn(z.shape, generator=gen, device=device)) if kind == "gauss" else \
                 (lambda z: torch.sqrt(z.clamp_min(0) / v) * torch.randn(z.shape, generator=gen, device=device))
            for name, S in (("train_new", max(h0, w0)), ("train_old", 0)):
                n = (x + _at_full_res(fn, x, S)).clamp(0, 1)
                n = (torch.round(n * 255)).cpu().numpy().transpose(1, 2, 0)[..., ::-1]
                res[name] = (n - clean)[top:top + h, left:left + w]
            for name, d in res.items():
                z = d - d.mean()
                corr = 0.5 * ((z[1:] * z[:-1]).mean() + (z[:, 1:] * z[:, :-1]).mean()) / max(z.var(), 1e-9)
                stats.setdefault((kind, v, name), []).append((float(d.std()), float(corr)))
    rows = []
    for (kind, v, name), vals in stats.items():
        a = np.array(vals)
        rows.append(dict(condition=f"{kind}_{v}", pipeline=name, noise_std=round(float(a[:, 0].mean()), 2),
                         neighbour_corr=round(float(a[:, 1].mean()), 3)))
    return rows
