"""Data preparation for the noise-consistency study: downloads with checksums, WIDER FACE -> YOLO with every valid
face kept, a fixed dev split, a DARK FACE subset, and fast per-session copies to Colab's local disk."""
import hashlib, io, json, os, random, shutil, subprocess, time, urllib.request, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HF = "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data"
GT = "https://raw.githubusercontent.com/biubug6/Pytorch_Retinaface/b984b4b775b2c4dced95c1eadd195a5c7d32a60b/widerface_evaluate/ground_truth"
FILES = {
    "WIDER_train.zip": (f"{HF}/WIDER_train.zip", "e23b76129c825cafae8be944f65310b2e1ba1c76885afe732f179c41e5ed6d59"),
    "WIDER_val.zip": (f"{HF}/WIDER_val.zip", "f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a"),
    "wider_face_split.zip": (f"{HF}/wider_face_split.zip", "c7561e4f5e7a118c249e0a5c5c902b0de90bbf120d7da9fa28d99041f68a8a5c"),
    "gt/wider_face_val.mat": (f"{GT}/wider_face_val.mat", "1dfe6a9853950f9dde256b5e8bb75d8f272e6bc02a15ae1968f5a9b883f458cb"),
    "gt/wider_easy_val.mat": (f"{GT}/wider_easy_val.mat", "c2fb672d16f75653eb89fb8bc437a7d060896a71cd7a65c1a5a3e4479024099c"),
    "gt/wider_medium_val.mat": (f"{GT}/wider_medium_val.mat", "4a031970bc132cef5cfacd05068aabcf4fe15d4a31a1e9f4f00eb134fdf449c1"),
    "gt/wider_hard_val.mat": (f"{GT}/wider_hard_val.mat", "bb1af19dc5bc4dd9517dd8ae8096326c68175f2c3411763bdd4f23fa98638b78"),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


# Files kept on Drive (needed every session) vs. downloaded to Colab's disk only (needed once, to build the dataset)
KEEP_ON_DRIVE = {"WIDER_val.zip", "gt/wider_face_val.mat", "gt/wider_easy_val.mat", "gt/wider_medium_val.mat",
                 "gt/wider_hard_val.mat"}


def fetch_all(drive_data, tmp="/content/dl", only=None):
    """Downloads each file once, verified by checksum. Val + ground truth go to Drive; the training zips stay on
    Colab's disk (they are only needed to build wider_yolo_full.zip). Safe to run again."""
    os.makedirs(f"{drive_data}/gt", exist_ok=True)
    os.makedirs(f"{tmp}/gt", exist_ok=True)
    out = {}
    for name, (url, want) in FILES.items():
        if only and name not in only:
            continue
        dst = Path(drive_data if name in KEEP_ON_DRIVE else tmp) / name
        ok = dst.with_name(dst.name + ".ok")
        if dst.exists() and (ok.exists() or sha256(dst) == want):
            ok.touch()
            print(f"OK (already there)   {name}")
            out[name] = str(dst)
            continue
        t0 = time.time()
        loc = Path(tmp) / (name + ".part")
        loc.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, loc)
        got = sha256(loc)
        if got != want:
            raise RuntimeError(f"{name}: checksum mismatch ({got[:12]}...). Stop and tell Claude.")
        shutil.move(str(loc), dst) if dst.parent == loc.parent else shutil.copy(loc, dst)
        ok.touch()
        print(f"OK (downloaded, {time.time() - t0:.0f} s)  {name}")
        out[name] = str(dst)
    return out


def parse_wider_gt(text):
    """WIDER bbx_gt file -> {'event/name.jpg': [(x, y, w, h, invalid), ...]}. An image with 0 faces is followed by
    one line of zeros, which is skipped (the old converter's bug dropped the next image instead)."""
    lines = [l.strip() for l in text.splitlines()]
    out, i = {}, 0
    while i < len(lines):
        name = lines[i]
        if not name:
            i += 1
            continue
        n = int(lines[i + 1])
        rows = []
        for j in range(max(n, 1)):
            v = lines[i + 2 + j].split()
            if n > 0:
                rows.append((float(v[0]), float(v[1]), float(v[2]), float(v[3]), int(v[7])))
        out[name] = rows
        i += 2 + max(n, 1)
    return out


def build_yolo(drive_data, src_dir="/content/dl", work="/content/build", dev_n=500, seed=42):
    """Builds images/{train,dev} (original JPEG bytes, not re-encoded) and labels/{train,dev}, keeping every face with
    width and height > 0 that is not flagged invalid. Writes data/wider_yolo_full.zip to Drive. Returns counts."""
    work = Path(work)
    if work.exists():
        shutil.rmtree(work)
    with zipfile.ZipFile(f"{src_dir}/wider_face_split.zip") as z:
        txt = z.read([n for n in z.namelist() if n.endswith("wider_face_train_bbx_gt.txt")][0]).decode()
    ann = parse_wider_gt(txt)
    names = sorted(ann)
    rng = random.Random(seed)
    dev = set(rng.sample(names, dev_n))
    stats = {"train": [0, 0, 0, 0], "dev": [0, 0, 0, 0]}          # images, faces kept, faces <= 10 px kept, dropped
    with zipfile.ZipFile(f"{src_dir}/WIDER_train.zip") as z:
        member = {n.split("WIDER_train/images/")[-1]: n for n in z.namelist() if n.endswith(".jpg")}
        missing = [n for n in names if n not in member]
        if missing:
            raise RuntimeError(f"{len(missing)} annotated images missing from WIDER_train.zip, e.g. {missing[:2]}")
        for k, name in enumerate(names):
            split = "dev" if name in dev else "train"
            stem = name.replace("/", "__")[:-4]
            data = z.read(member[name])
            W, H = Image.open(io.BytesIO(data)).size
            rows = []
            for x, y, w, h, inv in ann[name]:
                x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
                if inv or w <= 0 or h <= 0 or x2 <= x1 or y2 <= y1:
                    stats[split][3] += 1
                    continue
                rows.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                stats[split][1] += 1
                stats[split][2] += (w <= 10 or h <= 10)
            for sub, payload in (("images", data), ("labels", "\n".join(rows).encode())):
                p = work / sub / split / (stem + (".jpg" if sub == "images" else ".txt"))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload)
            stats[split][0] += 1
            if (k + 1) % 2000 == 0:
                print(f"  {k + 1}/{len(names)} images converted", flush=True)
    (work / "split_info.json").write_text(json.dumps({"seed": seed, "dev": sorted(dev), "stats": stats}, indent=0))
    zpath = f"{drive_data}/wider_yolo_full.zip"
    tmp = "/content/wider_yolo_full.zip"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(work.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(work))
    shutil.copy(tmp, zpath)
    return stats


# ---------------------------------------------------------------- DARK FACE
def kaggle_download(dest="/content/darkface_raw", dataset="soumikrakshit/dark-face-dataset"):
    """Needs the Colab secret KAGGLE_API_TOKEN (notebook access switched on)."""
    from google.colab import userdata
    tok = userdata.get("KAGGLE_API_TOKEN")
    env = {**os.environ, "KAGGLE_API_TOKEN": tok}
    os.makedirs(dest, exist_ok=True)
    r = subprocess.run(["kaggle", "datasets", "download", "-d", dataset, "-p", dest, "--unzip"],
                       env=env, capture_output=True, text=True)
    print(r.stdout[-1500:])
    if r.returncode != 0:
        print(r.stderr[-1500:].replace(tok, "***"))
        raise RuntimeError("Kaggle download failed (message above). Check the secret and that you accepted the "
                           "dataset's terms on its Kaggle page.")


def show_tree(root, depth=3, per_dir=4):
    root = Path(root)
    for d, subdirs, files in os.walk(root):
        lvl = Path(d).relative_to(root).parts
        if len(lvl) > depth:
            continue
        print("  " * len(lvl) + f"{Path(d).name}/  ({len(files)} files)")
        for f in sorted(files)[:per_dir]:
            print("  " * (len(lvl) + 1) + f)


def find_labelled_pairs(root):
    """Finds image files that have a label .txt with the same stem; prints one label file to confirm the format."""
    root = Path(root)
    imgs = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    labels = {p.stem: p for p in root.rglob("*.txt")}
    pairs = sorted((s, imgs[s], labels[s]) for s in imgs.keys() & labels.keys())
    print(f"images: {len(imgs)}, label files: {len(labels)}, matched pairs: {len(pairs)}")
    if pairs:
        print(f"example label file {pairs[0][2].relative_to(root)}:")
        print(pairs[0][2].read_text()[:300])
    return pairs


def parse_darkface_label(text):
    """Expected DARK FACE format: first line = number of faces, then 'x1 y1 x2 y2' per face. Returns (n,4) and a
    flag saying whether the stated count matched."""
    lines = [l.split() for l in text.splitlines() if l.strip()]
    stated = int(float(lines[0][0])) if lines and len(lines[0]) == 1 else None
    rows = [list(map(float, l[:4])) for l in lines if len(l) >= 4]
    return np.array(rows, np.float64).reshape(-1, 4), (stated is None or stated == len(rows))


def build_darkface_subset(pairs, drive_data, n=1000, seed=42):
    rng = random.Random(seed)
    pick = sorted(rng.sample(pairs, min(n, len(pairs))))
    bad, faces = 0, 0
    tmp = "/content/darkface_subset.zip"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for stem, img, lab in pick:
            boxes, ok = parse_darkface_label(lab.read_text())
            bad += not ok
            W, H = Image.open(img).size
            if len(boxes) and (boxes[:, 2] <= boxes[:, 0]).any():
                raise RuntimeError(f"{lab.name}: boxes are not x1 y1 x2 y2. Stop and tell Claude.")
            if len(boxes) and (boxes[:, [2, 3]].max(0) > [W + 2, H + 2]).any():
                raise RuntimeError(f"{lab.name}: boxes fall outside the image. Stop and tell Claude.")
            faces += len(boxes)
            z.write(img, f"images/{stem}{img.suffix.lower()}")
            z.writestr(f"labels/{stem}.txt", "\n".join(" ".join(f"{v:.1f}" for v in b) for b in boxes))
        z.writestr("subset_info.json", json.dumps({"seed": seed, "n": len(pick), "faces": faces}))
    shutil.copy(tmp, f"{drive_data}/darkface_subset_{len(pick)}.zip")
    return len(pick), faces, bad


# ---------------------------------------------------------------- every session
def prepare_local(drive_data, local="/content/ncs_data"):
    """Copies the zips from Drive to Colab's local disk and unpacks the training set. About 1-3 minutes."""
    local = Path(local)
    (local / "wider").mkdir(parents=True, exist_ok=True)
    if not (local / "wider" / ".done").exists():
        t0 = time.time()
        shutil.copy(f"{drive_data}/wider_yolo_full.zip", local / "wider_yolo_full.zip")
        with zipfile.ZipFile(local / "wider_yolo_full.zip") as z:
            z.extractall(local / "wider")
        (local / "wider_yolo_full.zip").unlink()
        (local / "wider" / ".done").touch()
        print(f"Training data ready in {time.time() - t0:.0f} s")
    for f in ["WIDER_val.zip"] + [p.name for p in Path(drive_data).glob("darkface_subset_*.zip")]:
        if not (local / f).exists():
            shutil.copy(f"{drive_data}/{f}", local / f)
    (local / "gt").mkdir(exist_ok=True)
    for f in Path(drive_data, "gt").glob("*.mat"):
        shutil.copy(f, local / "gt" / f.name)
    yaml = local / "wider.yaml"
    yaml.write_text(f"path: {local / 'wider'}\ntrain: images/train\nval: images/dev\nnames:\n  0: face\n")
    return yaml
