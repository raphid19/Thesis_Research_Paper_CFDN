"""Evaluation for the noise-consistency study: official WIDER FACE Easy/Medium/Hard scoring, 16 conditions,
both YOLO26 heads from one forward pass, and DARK FACE AP at IoU 0.5."""
import glob, json, math, os, random, time, zipfile, zlib
import cv2, numpy as np, torch
from scipy.io import loadmat
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

CONDITIONS = [("clean", 0), ("gauss", 10), ("gauss", 25), ("gauss", 50),
              ("poisson", 60), ("poisson", 25), ("poisson", 12),
              ("sp", 0.02), ("sp", 0.05), ("sp", 0.10),
              ("jpeg", 30), ("jpeg", 15), ("jpeg", 5),
              ("blur", 1), ("blur", 2), ("blur", 3)]
SEEN = ("gauss", "poisson")
HEADS = ("o2o", "o2m")
TAGS = [k if k == "clean" else f"{k}_{v}" for k, v in CONDITIONS]
SETTINGS = ("easy", "medium", "hard")
IMGSZ, CONF, IOU, MAX_DET, SEED, SHARD, T = 640, 0.001, 0.7, 1000, 42, 100, 1000


# ---------------- ground truth ----------------
def load_gt(gt_dir):
    m = loadmat(f"{gt_dir}/wider_face_val.mat")
    keep = {s: loadmat(f"{gt_dir}/wider_{s}_val.mat")["gt_list"] for s in SETTINGS}
    out = []
    for e in range(len(m["event_list"])):
        event = str(m["event_list"][e][0][0])
        for j in range(len(m["file_list"][e][0])):
            boxes = m["face_bbx_list"][e][0][j][0].astype(np.float64).reshape(-1, 4)
            masks = {}
            for s in SETTINGS:
                k = np.zeros(len(boxes), bool)
                k[keep[s][e][0][j][0].ravel().astype(int) - 1] = True
                masks[s] = k
            out.append(dict(name=f"{event}/{m['file_list'][e][0][j][0][0]}.jpg", boxes=boxes, keep=masks))
    return out


# ---------------- noise (full resolution, before resizing, fixed seed per image) ----------------
def corrupt(img, kind, v, name):
    if kind == "clean":
        return img
    rng = np.random.default_rng(zlib.crc32(f"{SEED}|{name}|{kind}|{v}".encode()))
    if kind == "gauss":
        x = img + rng.standard_normal(img.shape, dtype=np.float32) * v
    elif kind == "poisson":
        x = 255.0 * rng.poisson(v * img.astype(np.float32) / 255.0) / v
    elif kind == "sp":                                   # whole pixels, half black and half white
        u, x = rng.random(img.shape[:2]), img.copy()
        x[u < v / 2] = 0
        x[u > 1 - v / 2] = 255
        return x
    elif kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(v)])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(v))
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


class NoisyVal(torch.utils.data.Dataset):
    def __init__(self, zip_path, names):
        self.zip_path, self.names, self.z = zip_path, names, None
        with zipfile.ZipFile(zip_path) as z:
            self.member = {"/".join(n.split("/")[-2:]): n for n in z.namelist() if n.endswith(".jpg")}
        missing = [n for n in names if n not in self.member]
        assert not missing, f"{len(missing)} images missing from {zip_path}, e.g. {missing[:2]}"

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        if self.z is None:
            cv2.setNumThreads(1)
            self.z = zipfile.ZipFile(self.zip_path)
        n = self.names[i]
        img = cv2.imdecode(np.frombuffer(self.z.read(self.member[n]), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        r = min(IMGSZ / h, IMGSZ / w, 1.0)
        nh, nw = round(h * r), round(w * r)
        top, left = round((IMGSZ - nh) / 2 - 0.1), round((IMGSZ - nw) / 2 - 0.1)
        lb = LetterBox((IMGSZ, IMGSZ), auto=False, scaleup=False)
        x = np.stack([lb(image=corrupt(img, k, v, n)) for k, v in CONDITIONS])
        x = np.ascontiguousarray(x[..., ::-1].transpose(0, 3, 1, 2))
        return torch.from_numpy(x), np.array([r, left, top, w, h], np.float64)


# ---------------- inference, saved in shards so a disconnect loses little ----------------
def load_model(path, device):
    """Unfused model: in eval mode it returns the one-to-one output and the raw one-to-many predictions."""
    net = YOLO(path).model.float()
    for m in net.modules():
        m._forward_hooks.clear()
    net = net.to(device).eval()
    det = net.model[-1]
    assert getattr(det, "end2end", False), f"{path} does not have the NMS-free head"
    det.max_det = MAX_DET
    return net.half() if device == "cuda" else net


def both_heads(net, x):
    """Returns two lists (one per image) of (n, 5) arrays in letterbox pixels: o2o and o2m (after NMS)."""
    from ultralytics.utils import nms
    with torch.inference_mode():
        y, preds = net(x)
        z = net.model[-1]._inference(preds["one2many"]).float()     # boxes come out as x1y1x2y2 in end2end mode
        z[:, :4] = torch.cat(((z[:, :2] + z[:, 2:4]) / 2, z[:, 2:4] - z[:, :2]), 1)   # NMS expects centre, width, height
        o2m = nms.non_max_suppression(z, conf_thres=CONF, iou_thres=IOU, max_det=MAX_DET)
    o2o = [d[d[:, 4] > CONF][:, :5].float().cpu().numpy() for d in y]
    return o2o, [d[:, :5].float().cpu().numpy() for d in o2m]


def image_order(gt):
    names = [g["name"] for g in gt]
    random.Random(SEED).shuffle(names)                   # any partial run is a random sample
    return names


def run_inference(models, wider_zip, gt, out_dir, n_images=None, workers=2, names=None):
    os.makedirs(out_dir, exist_ok=True)
    meta = dict(conditions=TAGS, heads=HEADS, imgsz=IMGSZ, conf=CONF, iou=IOU, max_det=MAX_DET, seed=SEED, shard=SHARD,
                models={k: [p, os.path.getsize(p)] for k, p in models.items()})
    mp = f"{out_dir}/meta.json"
    if os.path.exists(mp):
        assert json.load(open(mp)) == json.loads(json.dumps(meta)), \
            f"{out_dir} was made with other models or settings. Use a new folder."
    else:
        json.dump(meta, open(mp, "w"), indent=1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = names or image_order(gt)
    total = math.ceil((n_images or len(names)) / SHARD)
    todo = [s for s in range(total) if not os.path.exists(f"{out_dir}/shard_{s:03d}.npz")]
    print(f"{total - len(todo)} of {total} shards already done")
    if not todo:
        return
    nets = {k: load_model(p, device) for k, p in models.items()}
    t0 = time.time()
    for c, s in enumerate(todo):
        part = names[s * SHARD:(s + 1) * SHARD]
        loader = torch.utils.data.DataLoader(NoisyVal(wider_zip, part), batch_size=None, num_workers=workers)
        keys = [f"{k}|{h}" for k in nets for h in HEADS]
        dets, counts = {k: [] for k in keys}, {k: [] for k in keys}
        for x, meta_i in loader:
            r, left, top, w, h = [float(v) for v in meta_i]
            x = x.to(device)
            x = (x.half() if device == "cuda" else x.float()) / 255
            for k, net in nets.items():
                for head, out in zip(HEADS, both_heads(net, x)):
                    row = []
                    for d in out:
                        d = d[np.argsort(-d[:, 4], kind="stable")].copy()
                        d[:, [0, 2]] = ((d[:, [0, 2]] - left) / r).clip(0, w)
                        d[:, [1, 3]] = ((d[:, [1, 3]] - top) / r).clip(0, h)
                        dets[f"{k}|{head}"].append(d.astype(np.float32))
                        row.append(len(d))
                    counts[f"{k}|{head}"].append(row)
        data = {"names": np.array(part)}
        for k in keys:
            data[f"d|{k}"] = np.concatenate(dets[k])
            data[f"n|{k}"] = np.array(counts[k], np.int32)
        tmp = f"{out_dir}/tmp.npz"
        np.savez_compressed(tmp, **data)
        os.replace(tmp, f"{out_dir}/shard_{s:03d}.npz")
        el = time.time() - t0
        print(f"shard {s + 1}/{total} saved | {el / 60:.1f} min | about {el / (c + 1) * (len(todo) - c - 1) / 60:.0f} min left", flush=True)


# ---------------- official scoring, vectorised ----------------
def overlaps(p, g):
    """p: xyxy, g: xywh, with the +1 pixel convention of the official code."""
    gx2, gy2 = g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]
    iw = np.minimum(p[:, None, 2], gx2) - np.maximum(p[:, None, 0], g[:, 0]) + 1
    ih = np.minimum(p[:, None, 3], gy2) - np.maximum(p[:, None, 1], g[:, 1]) + 1
    inter = iw.clip(0) * ih.clip(0)
    inter[(iw <= 0) | (ih <= 0)] = 0
    pa = (p[:, 2] - p[:, 0] + 1) * (p[:, 3] - p[:, 1] + 1)
    ga = (g[:, 2] + 1) * (g[:, 3] + 1)
    return inter / (pa[:, None] + ga - inter)


def image_curves(p, g, lo, hi):
    """Per-image (proposals, hits) at 1000 score thresholds, for each setting."""
    out = np.zeros((3, T, 2), np.int32)
    if len(p) == 0 or len(g["boxes"]) == 0:
        return out
    p = p.astype(np.float64)
    score = (p[:, 4] - lo) / (hi - lo)
    o = overlaps(p, g["boxes"])
    best, hit = o.argmax(1), o.max(1) >= 0.5
    n = np.searchsorted(-score, -(1 - (np.arange(T) + 1) / T), side="right")     # predictions kept at each threshold
    ok = n > 0
    for i, s in enumerate(SETTINGS):
        kept = hit & g["keep"][s][best]
        ignored = hit & ~g["keep"][s][best]
        first = np.zeros(len(p), bool)
        idx = np.flatnonzero(kept)
        first[idx[np.unique(best[idx], return_index=True)[1]]] = True
        out[i, ok, 0] = np.cumsum(~ignored)[n[ok] - 1]
        out[i, ok, 1] = np.cumsum(first)[n[ok] - 1]
    return out


def average_precision(prop, hits, faces):
    """prop, hits: (..., T); faces: (...)."""
    prec = np.divide(hits, prop, out=np.zeros_like(hits, dtype=np.float64), where=prop > 0)
    rec = hits / np.asarray(faces, np.float64)[..., None]
    env = np.maximum.accumulate(prec[..., ::-1], -1)[..., ::-1]
    return (np.diff(rec, axis=-1, prepend=0) * env).sum(-1)


def score(out_dir, gt, n_boot=1000):
    """Returns {model: {tag: {setting: AP}}} and paired-bootstrap samples for the Hard subset."""
    files = sorted(glob.glob(f"{out_dir}/shard_*.npz"))
    assert files, "No shards found. Run the inference cell first."
    by_name = {g["name"]: g for g in gt}
    shards = [np.load(f) for f in files]
    names = np.concatenate([z["names"] for z in shards])
    models = [k[2:] for k in shards[0].files if k.startswith("d|")]
    G = [by_name[n] for n in names]
    faces = np.array([[g["keep"][s].sum() for s in SETTINGS] for g in G])
    W = np.random.default_rng(SEED).multinomial(len(G), np.full(len(G), 1 / len(G)), size=n_boot).astype(np.float32)
    ap, boot = {}, {}
    for m in models:
        per = []                                         # per[image][condition] -> detections
        for z in shards:
            n = z[f"n|{m}"]
            cut = np.split(z[f"d|{m}"], np.cumsum(n.ravel())[:-1])
            per += [cut[i * len(TAGS):(i + 1) * len(TAGS)] for i in range(len(n))]
        ap[m], boot[m] = {}, {}
        for c, tag in enumerate(TAGS):
            s = np.concatenate([p[c][:, 4] for p in per]).astype(np.float64)
            C = np.stack([image_curves(p[c], g, s.min(), s.max()) for p, g in zip(per, G)])     # image, setting, T, 2
            ap[m][tag] = {k: float(average_precision(C[:, i, :, 0].sum(0), C[:, i, :, 1].sum(0), faces[:, i].sum()))
                          for i, k in enumerate(SETTINGS)}
            H = (W @ C[:, 2].reshape(len(G), -1).astype(np.float32)).reshape(n_boot, T, 2).astype(np.float64)
            boot[m][tag] = average_precision(H[..., 0], H[..., 1], W @ faces[:, 2])
        print("scored", m, flush=True)
    return ap, boot, len(G)


# ---------------------------------------------------------------- DARK FACE (real low light), AP at IoU 0.5
def read_darkface(zip_path):
    """Our DARK FACE subset zip: images/<id>.png|jpg and labels/<id>.txt with lines 'x1 y1 x2 y2'."""
    with zipfile.ZipFile(zip_path) as z:
        imgs = sorted(n for n in z.namelist() if n.startswith("images/") and not n.endswith("/"))
        gt = {}
        for n in imgs:
            stem = n.split("/")[-1].rsplit(".", 1)[0]
            rows = [list(map(float, l.split()[:4])) for l in z.read(f"labels/{stem}.txt").decode().splitlines() if len(l.split()) >= 4]
            gt[n] = np.array(rows, np.float64).reshape(-1, 4)
    return imgs, gt


def voc_ap_iou50(dets, gts, ignore=None):
    """dets: list of (n,5) xyxy+score per image; gts: list of (m,4) xyxy; ignore: list of (m,) bool, True = a face
    that is not scored (WIDER-style): a detection on it (IoU >= 0.5) counts as neither hit nor false alarm.
    Greedy matching by score, unscored faces matched only when no scored face is left; all-point AP."""
    rows, npos = [], 0
    for i, (d, g) in enumerate(zip(dets, gts)):
        ig = np.zeros(len(g), bool) if ignore is None else ignore[i]
        npos += int((~ig).sum())
        if len(d) == 0:
            continue
        d = d[np.argsort(-d[:, 4], kind="stable")]
        used = np.zeros(len(g), bool)
        for b in d:
            ok = 0
            if len(g):
                iw = (np.minimum(b[2], g[:, 2]) - np.maximum(b[0], g[:, 0])).clip(0)
                ih = (np.minimum(b[3], g[:, 3]) - np.maximum(b[1], g[:, 1])).clip(0)
                inter = iw * ih
                iou = inter / ((b[2] - b[0]) * (b[3] - b[1]) + (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]) - inter)
                cand = np.where(~ig & ~used & (iou >= 0.5))[0]
                if len(cand):
                    used[cand[iou[cand].argmax()]], ok = True, 1
                elif (ig & (iou >= 0.5)).any():
                    continue                       # on an unscored face: skip this detection
            rows.append((b[4], ok))
    if not rows or npos == 0:
        return 0.0
    rows.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in rows])
    fp = np.cumsum([1 - r[1] for r in rows])
    rec, prec = tp / npos, tp / np.maximum(tp + fp, 1e-12)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], rec])) * env))


DARK_MIN_H = 20      # second DARK FACE number: faces shorter than this (full photo, px) are not scored


def eval_darkface(models, zip_path, device=None):
    """Returns {model: {head: AP, head_h20: AP with faces under 20 px unscored}} on the DARK FACE subset."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    imgs, gt = read_darkface(zip_path)
    lb = LetterBox((IMGSZ, IMGSZ), auto=False, scaleup=False)
    res = {}
    z = zipfile.ZipFile(zip_path)
    for k, p in models.items():
        net = load_model(p, device)
        dets = {h: [] for h in HEADS}
        for n in imgs:
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            r = min(IMGSZ / h, IMGSZ / w, 1.0)
            top, left = round((IMGSZ - round(h * r)) / 2 - 0.1), round((IMGSZ - round(w * r)) / 2 - 0.1)
            x = torch.from_numpy(np.ascontiguousarray(lb(image=img)[..., ::-1].transpose(2, 0, 1)))[None].to(device)
            x = (x.half() if device == "cuda" else x.float()) / 255
            for head, out in zip(HEADS, both_heads(net, x)):
                d = out[0].copy()
                d[:, [0, 2]] = ((d[:, [0, 2]] - left) / r).clip(0, w)
                d[:, [1, 3]] = ((d[:, [1, 3]] - top) / r).clip(0, h)
                dets[head].append(d)
        G = [gt[n] for n in imgs]
        small = [(g[:, 3] - g[:, 1]) < DARK_MIN_H for g in G]
        res[k] = {**{h: voc_ap_iou50(dets[h], G) for h in HEADS},
                  **{f"{h}_h{DARK_MIN_H}": voc_ap_iou50(dets[h], G, small) for h in HEADS}}
        print("DARK FACE", k, {h: round(v, 4) for h, v in res[k].items()}, flush=True)
    return res
