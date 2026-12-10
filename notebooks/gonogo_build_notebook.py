"""Builds CF_Hack_BrycLabs_1.ipynb (go/no-go tests for the three eyes)."""
import json

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.strip("\n").splitlines(keepends=True)})


md(r"""
# BrycLabs go/no-go test: do the three eyes work on our data?

**Goal:** before building the full pipeline, test each detector on ~25 varied images from the dataset.

| Test | Model | Question it answers |
|---|---|---|
| Eye 1 · rarity map | DINOv2 (with registers) | Does "rare within its own photo" point at damage or at clutter? |
| Eye 3 · SAM 3 masks | facebook/sam3.1 → sam3 | Do damage prompts (crack, mold, stain…) give useful outlines? |
| Eye 2 · VLM look | Qwen3-VL-8B (4-bit) → 4B | Does it describe damage sensibly? Does zooming find more than the full view? |

**How to run:** `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`.
Allow Drive access and the `HF_TOKEN` secret when Colab asks.

**Resumable:** results are written per image to `MyDrive/bryclabs_runs/<RUN_NAME>/`. If the session dies, reconnect and *Run all* again; finished images are skipped.

**Order:** fast tests first (Eye 1, SAM 3), slow VLM test last, so a disconnect loses the least.
""")

code(r"""
# ============================== CONFIG ==============================
RUN_NAME = "gonogo_v1"          # change to start a fresh run folder
N_IMAGES = 25                   # one image from each of N random case folders
SEED = 42                       # makes the sample repeatable

RUN_EYE1 = True
RUN_SAM = True
RUN_VLM = True

DATA_FOLDER_PREFIX = "BrycLabs Hackathon"     # shortcut name in My Drive starts with this
RESULTS_ROOT = "/content/drive/MyDrive/bryclabs_runs"

# Eye 1 (rarity)
DINO_MODEL = "facebook/dinov2-with-registers-base"
EYE1_LONG_SIDE = 896            # image long side fed to DINOv2 (multiple of 14 enforced)
EYE1_K_FRACTION = 0.03          # compare each patch with its k most similar patches (k = 3% of patches)
EYE1_EXCLUDE_RADIUS = 1         # ignore direct grid neighbours when searching similar patches

# Eye 3 (SAM 3)
SAM_MODELS = ["facebook/sam3.1", "facebook/sam3"]   # first one that loads is used
SAM_THRESHOLD = 0.40
SAM_PROMPT_BATCH = 4
SAM_INPUT_MAX_SIDE = 2048
DAMAGE_PROMPTS = ["crack", "hole", "mold", "water stain", "peeling paint", "chipped edge",
                  "scratch", "rust", "burn mark", "soot", "dent", "missing tile",
                  "broken glass", "bubbling paint", "damp patch"]
PART_PROMPTS = ["wall", "floor", "ceiling", "window", "pipe", "tile", "door"]

# Eye 2 (VLM)
VLM_MODELS = ["Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-4B-Instruct"]   # first that loads is used
VLM_MAX_SIDE = 1024             # long side of every image/crop sent to the VLM
VLM_MAX_NEW_TOKENS = 450
TILE_GRID = 2                   # 2 -> 4 zoomed tiles per image (from full resolution)
TILE_OVERLAP = 0.10

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff"}
""")

code(r"""
# ============================== SETUP ==============================
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!pip -q install -U transformers accelerate bitsandbytes pillow-heif opencv-python-headless
""")

code(r"""
from google.colab import drive, userdata
drive.mount("/content/drive")

from huggingface_hub import login
login(token=userdata.get("HF_TOKEN"))
print("Drive mounted, Hugging Face login OK")
""")

code(r"""
import os, glob, json, time, random, shutil, gc, re, textwrap, traceback, datetime, csv
import numpy as np, pandas as pd, torch, cv2
from PIL import Image, ImageOps
import pillow_heif
pillow_heif.register_heif_opener()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import transformers

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
OUT = os.path.join(RESULTS_ROOT, RUN_NAME)
for sub in ["eye1", "sam", "vlm", "summary"]:
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
SAMPLE_DIR = "/content/sample"
os.makedirs(SAMPLE_DIR, exist_ok=True)
TIMINGS_CSV = os.path.join(OUT, "timings.csv")
RUN_INFO = {"run_name": RUN_NAME, "gpu": GPU_NAME, "torch": torch.__version__,
            "transformers": transformers.__version__, "started": datetime.datetime.now().isoformat()}
print(RUN_INFO)
print("Results folder:", OUT)


TIMING_FIELDS = ["stage", "image_id", "seconds", "peak_gpu_gb", "n_prompts", "tokens_in", "tokens_out"]


def log_time(stage, image_id, seconds, **extra):
    row = {k: "" for k in TIMING_FIELDS}
    row.update({"stage": stage, "image_id": image_id, "seconds": round(seconds, 3),
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE == "cuda" else 0})
    row.update({k: v for k, v in extra.items() if k in TIMING_FIELDS})
    new = not os.path.exists(TIMINGS_CSV)
    with open(TIMINGS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def load_rgb(path):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def resize_max(im, max_side):
    w, h = im.size
    s = max_side / max(w, h)
    if s >= 1:
        return im
    return im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)


def free_gpu():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def wrap(text, width=60):
    return "\n".join(textwrap.fill(line, width) for line in str(text).splitlines())
""")

md("## 1 · Find the dataset, inventory it, pick a varied sample")

code(r"""
cands = sorted(glob.glob(f"/content/drive/MyDrive/{DATA_FOLDER_PREFIX}*"))
if not cands:
    cands = sorted(glob.glob(f"/content/drive/.shortcut-targets-by-id/*/{DATA_FOLDER_PREFIX}*"))
assert cands, ("Dataset folder not found. Check that the shortcut is in My Drive and starts with "
               f"'{DATA_FOLDER_PREFIX}'. Folders in My Drive: {os.listdir('/content/drive/MyDrive')}")
DATA_ROOT = cands[0]
print("Dataset folder:", DATA_ROOT)

INV_CSV = os.path.join(OUT, "inventory.csv")
if os.path.exists(INV_CSV):
    inv = pd.read_csv(INV_CSV)
    print("Loaded existing inventory")
else:
    t0 = time.time()
    rows = []
    for root, _, files in os.walk(DATA_ROOT):
        rel_root = os.path.relpath(root, DATA_ROOT)
        case = rel_root.split(os.sep)[0] if rel_root != "." else "(root)"
        for fn in files:
            p = os.path.join(root, fn)
            try:
                size = os.path.getsize(p)
            except OSError:
                size = -1
            rows.append({"case": case, "path": p, "file": fn,
                         "ext": os.path.splitext(fn)[1].lower(), "size_mb": round(size / 1e6, 3)})
    inv = pd.DataFrame(rows)
    inv.to_csv(INV_CSV, index=False)
    print(f"Inventory built in {time.time() - t0:.0f} s")

inv["is_image"] = inv["ext"].isin(IMG_EXT)
print(f"Case folders: {inv['case'].nunique()} | files: {len(inv)} | images: {int(inv['is_image'].sum())}")
print(f"Total size: {inv['size_mb'].sum() / 1e3:.1f} GB")
print("File types:\n", inv["ext"].value_counts().head(15).to_string())
print("Images per case (describe):\n", inv[inv.is_image].groupby("case").size().describe().round(1).to_string())
""")

code(r"""
SAMPLE_CSV = os.path.join(OUT, "sample_list.csv")
if os.path.exists(SAMPLE_CSV):
    sample = pd.read_csv(SAMPLE_CSV)
    print("Loaded existing sample list")
else:
    rng = random.Random(SEED)
    imgs = inv[inv.is_image]
    cases = sorted(imgs["case"].unique())
    rng.shuffle(cases)
    picked = []
    for case in cases:
        files = sorted(imgs[imgs.case == case]["path"].tolist())
        picked.append({"case": case, "source_path": rng.choice(files)})
        if len(picked) == N_IMAGES:
            break
    sample = pd.DataFrame(picked)
    sample.insert(0, "image_id", [f"img{i:02d}" for i in range(len(sample))])
    sample.to_csv(SAMPLE_CSV, index=False)

local_paths, sizes = [], []
for _, r in sample.iterrows():
    ext = os.path.splitext(r.source_path)[1].lower()
    lp = os.path.join(SAMPLE_DIR, f"{r.image_id}{ext}")
    if not os.path.exists(lp):
        shutil.copy(r.source_path, lp)
    local_paths.append(lp)
    try:
        sizes.append(load_rgb(lp).size)
    except Exception as e:
        print("Could not open", lp, e)
        sizes.append((0, 0))
sample["local_path"] = local_paths
sample["width"] = [s[0] for s in sizes]
sample["height"] = [s[1] for s in sizes]
sample = sample[sample.width > 0].reset_index(drop=True)
sample.to_csv(SAMPLE_CSV, index=False)
print(sample[["image_id", "case", "width", "height"]].to_string())

# contact sheet of the sample
n = len(sample); cols = 5; rows_ = int(np.ceil(n / cols))
fig, axes = plt.subplots(rows_, cols, figsize=(cols * 4, rows_ * 4))
for ax in np.array(axes).ravel():
    ax.axis("off")
for ax, (_, r) in zip(np.array(axes).ravel(), sample.iterrows()):
    ax.imshow(resize_max(load_rgb(r.local_path), 512))
    ax.set_title(f"{r.image_id} · {str(r.case)[:28]}", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "summary", "00_sample_contact_sheet.jpg"), dpi=80)
plt.close()
print("Saved contact sheet")
""")

md("""
## 2 · Eye 1 · rarity map (no text, no labels)
Each image is split into 14×14-pixel patches. A patch is *rare* when even its most similar patches elsewhere in the **same photo** look different.
This simple version compares against the whole photo (no surface masks yet), so clutter will also light up; that is expected. We are checking whether damage lights up **at all**.
""")

code(r"""
if RUN_EYE1:
    from transformers import AutoModel
    free_gpu()
    dino = AutoModel.from_pretrained(DINO_MODEL, torch_dtype=torch.float16).to(DEVICE).eval()
    n_reg = getattr(dino.config, "num_register_tokens", 0)
    MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])

    def eye1_rarity(im):
        w, h = im.size
        s = EYE1_LONG_SIDE / max(w, h)
        W = max(14, int(round(w * s / 14)) * 14); H = max(14, int(round(h * s / 14)) * 14)
        x = (np.asarray(im.resize((W, H), Image.BICUBIC), dtype=np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE, torch.float16)
        with torch.inference_mode():
            tok = dino(pixel_values=x).last_hidden_state[0, 1 + n_reg:].float()
        gh, gw = H // 14, W // 14
        f = torch.nn.functional.normalize(tok, dim=1)
        sim = f @ f.T
        yy, xx = torch.meshgrid(torch.arange(gh, device=DEVICE), torch.arange(gw, device=DEVICE), indexing="ij")
        yy, xx = yy.flatten(), xx.flatten()
        near = ((yy[:, None] - yy[None, :]).abs() <= EYE1_EXCLUDE_RADIUS) & \
               ((xx[:, None] - xx[None, :]).abs() <= EYE1_EXCLUDE_RADIUS)
        sim = sim.masked_fill(near, -1.0)
        k = max(5, int(EYE1_K_FRACTION * sim.shape[0]))
        score = 1.0 - sim.topk(k, dim=1).values.mean(dim=1)
        return score.reshape(gh, gw).cpu().numpy()

    def hotspot(grid):
        thr = grid.mean() + 2 * grid.std()
        mask = (grid >= thr).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h = stats[i, :4]
        gh, gw = grid.shape
        return [round(x / gw, 3), round(y / gh, 3), round((x + w) / gw, 3), round((y + h) / gh, 3)]

    for _, r in sample.iterrows():
        out_json = os.path.join(OUT, "eye1", f"{r.image_id}.json")
        if os.path.exists(out_json):
            continue
        try:
            im = load_rgb(r.local_path)
            t0 = time.time()
            grid = eye1_rarity(im)
            dt = time.time() - t0
            np.save(os.path.join(OUT, "eye1", f"{r.image_id}_grid.npy"), grid)
            view = resize_max(im, 1024)
            heat = cv2.resize(grid, view.size, interpolation=cv2.INTER_LINEAR)
            lo, hi = np.percentile(heat, 5), np.percentile(heat, 99.5)
            heat = np.clip((heat - lo) / (hi - lo + 1e-6), 0, 1)
            col = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
            over = (0.55 * np.asarray(view) + 0.45 * col).astype(np.uint8)
            Image.fromarray(over).save(os.path.join(OUT, "eye1", f"{r.image_id}_overlay.jpg"), quality=88)
            save_json({"image_id": r.image_id, "grid_shape": list(grid.shape),
                       "max": float(grid.max()), "mean": float(grid.mean()), "std": float(grid.std()),
                       "hotspot_box_norm": hotspot(grid), "seconds": round(dt, 3)}, out_json)
            log_time("eye1_dinov2", r.image_id, dt)
            print(f"{r.image_id}: {dt:.2f}s  max={grid.max():.3f}")
        except Exception:
            print(f"{r.image_id}: EYE1 FAILED\n{traceback.format_exc()}")
    del dino
    free_gpu()
    RUN_INFO["eye1_model"] = DINO_MODEL
""")

md("""
## 3 · Eye 3 · SAM 3 masks from our fixed prompt checklist
SAM 3 is a segmentation model, not an LLM: for each short noun phrase it returns masks, boxes and scores (often empty).
""")

code(r"""
if RUN_SAM:
    from transformers import Sam3Processor, Sam3Model
    free_gpu()
    sam, sam_proc, SAM_USED = None, None, None
    for mid in SAM_MODELS:
        try:
            sam_proc = Sam3Processor.from_pretrained(mid)
            sam = Sam3Model.from_pretrained(mid).to(DEVICE).eval()   # float32 for stability on T4
            SAM_USED = mid
            print("Loaded", mid)
            break
        except Exception as e:
            print(f"Could not load {mid}: {type(e).__name__}: {str(e)[:300]}")
    RUN_INFO["sam_model"] = SAM_USED

    PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
               (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40),
               (128, 0, 0), (0, 0, 128), (128, 128, 0)]

    def run_sam(im, prompts):
        dets = []
        for i in range(0, len(prompts), SAM_PROMPT_BATCH):
            chunk = prompts[i:i + SAM_PROMPT_BATCH]
            inputs = sam_proc(images=[im] * len(chunk), text=chunk, return_tensors="pt")
            target_sizes = inputs.get("original_sizes").tolist()
            inputs = {k: (v.to(DEVICE) if hasattr(v, "to") else v) for k, v in inputs.items()}
            with torch.inference_mode():
                outputs = sam(**inputs)
            res = sam_proc.post_process_instance_segmentation(
                outputs, threshold=SAM_THRESHOLD, mask_threshold=0.5, target_sizes=target_sizes)
            for label, rr in zip(chunk, res):
                masks = rr["masks"].cpu().numpy().astype(bool) if len(rr["masks"]) else []
                for m, b, s in zip(masks, rr["boxes"].cpu().numpy(), rr["scores"].cpu().numpy()):
                    dets.append({"label": label, "score": float(s), "box": [float(v) for v in b], "mask": m})
        return dets

    def draw(view, dets, scale):
        arr = np.asarray(view).copy()
        labels = sorted({d["label"] for d in dets})
        for d in dets:
            c = np.array(PALETTE[labels.index(d["label"]) % len(PALETTE)], dtype=np.float32)
            m = cv2.resize(d["mask"].astype(np.uint8), view.size, interpolation=cv2.INTER_NEAREST).astype(bool)
            arr[m] = (0.5 * arr[m] + 0.5 * c).astype(np.uint8)
            x1, y1, x2, y2 = [int(v * scale) for v in d["box"]]
            cv2.rectangle(arr, (x1, y1), (x2, y2), tuple(int(v) for v in c), 2)
            cv2.putText(arr, f'{d["label"]} {d["score"]:.2f}', (x1 + 3, max(14, y1 + 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, tuple(int(v) for v in c), 2)
        return Image.fromarray(arr)

    if sam is None:
        print("SAM 3 not available: skipping this test")
    else:
        for _, r in sample.iterrows():
            out_json = os.path.join(OUT, "sam", f"{r.image_id}.json")
            if os.path.exists(out_json):
                continue
            try:
                im = resize_max(load_rgb(r.local_path), SAM_INPUT_MAX_SIDE)
                W, H = im.size
                t0 = time.time()
                dmg = run_sam(im, DAMAGE_PROMPTS)
                t_dmg = time.time() - t0
                t1 = time.time()
                parts = run_sam(im, PART_PROMPTS)
                t_parts = time.time() - t1
                view = resize_max(im, 1024)
                scale = view.size[0] / W
                draw(view, dmg, scale).save(os.path.join(OUT, "sam", f"{r.image_id}_damage.jpg"), quality=88)
                draw(view, parts, scale).save(os.path.join(OUT, "sam", f"{r.image_id}_parts.jpg"), quality=88)
                def strip(ds):
                    return [{"label": d["label"], "score": round(d["score"], 3),
                             "box_norm": [round(d["box"][0] / W, 3), round(d["box"][1] / H, 3),
                                          round(d["box"][2] / W, 3), round(d["box"][3] / H, 3)],
                             "area_frac": round(float(d["mask"].mean()), 4)} for d in ds]
                save_json({"image_id": r.image_id, "model": SAM_USED, "threshold": SAM_THRESHOLD,
                           "damage": strip(dmg), "parts": strip(parts),
                           "seconds_damage_prompts": round(t_dmg, 2), "seconds_part_prompts": round(t_parts, 2)},
                          out_json)
                log_time("sam3_damage_prompts", r.image_id, t_dmg, n_prompts=len(DAMAGE_PROMPTS))
                log_time("sam3_part_prompts", r.image_id, t_parts, n_prompts=len(PART_PROMPTS))
                found = sorted({d["label"] for d in dmg})
                print(f"{r.image_id}: {t_dmg:.1f}s+{t_parts:.1f}s  damage labels: {found}")
            except Exception:
                print(f"{r.image_id}: SAM FAILED\n{traceback.format_exc()}")
        del sam
        free_gpu()
""")

md("""
## 4 · Eye 2 · VLM, blind (no hint), full view vs zoomed tiles
Each image is asked once as a whole (downscaled to 1024 px, like an API would) and then as 4 tiles cut from the **full-resolution** original.
If tiles find damage the full view missed, zooming matters.
""")

code(r"""
VLM_PROMPT = '''You are inspecting a photo that a tenant uploaded to report possible damage in a building or apartment.
Look carefully at the whole image, including small details.
Report ONLY what is directly visible. Do not guess causes, costs, repairs or insurance.
If something could be normal texture (wood grain, grout lines, joints, shadows, reflections, dirt), say so instead of calling it damage.
Answer with JSON only, no other text:
{"damage_visible": "yes" | "no" | "unclear",
 "findings": [{"damage": "short name", "component": "wall / floor / ceiling / window / door / pipe / tile / furniture / other",
               "material": "plaster / paint / wood / tile / concrete / metal / glass / plastic / silicone / unknown",
               "location_in_image": "e.g. upper left", "visible_evidence": "what exactly you see",
               "confidence": "high" | "medium" | "low"}],
 "possible_false_alarms": ["normal textures or objects that could look like damage"],
 "image_quality": "good" | "blurry" | "dark" | "too far away" | "other"}'''
TILE_PREFIX = "This image is a zoomed-in section of a larger photo. "


def parse_json(text):
    t = re.sub(r"```(json)?", "", text).strip()
    a, b = t.find("{"), t.rfind("}")
    if a == -1 or b == -1:
        return None
    try:
        return json.loads(t[a:b + 1])
    except Exception:
        return None


def make_tiles(im, g=TILE_GRID, ov=TILE_OVERLAP):
    W, H = im.size
    tw, th = W / g, H / g
    tiles = []
    for i in range(g):
        for j in range(g):
            x1 = max(0, int(j * tw - ov * tw)); y1 = max(0, int(i * th - ov * th))
            x2 = min(W, int((j + 1) * tw + ov * tw)); y2 = min(H, int((i + 1) * th + ov * th))
            tiles.append(((x1 / W, y1 / H, x2 / W, y2 / H), im.crop((x1, y1, x2, y2))))
    return tiles


if RUN_VLM:
    from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
    free_gpu()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    vlm, vlm_proc, VLM_USED = None, None, None
    for mid in VLM_MODELS:
        try:
            vlm_proc = AutoProcessor.from_pretrained(mid)
            vlm = AutoModelForImageTextToText.from_pretrained(
                mid, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16).eval()
            VLM_USED = mid
            print("Loaded", mid, "| GPU GB:", round(torch.cuda.memory_allocated() / 1e9, 2))
            break
        except Exception as e:
            print(f"Could not load {mid}: {type(e).__name__}: {str(e)[:300]}")
            vlm = None
            free_gpu()
    RUN_INFO["vlm_model"] = VLM_USED

    def ask(img, prompt):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        inputs = vlm_proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                              return_dict=True, return_tensors="pt").to(vlm.device)
        n_in = int(inputs["input_ids"].shape[1])
        t0 = time.time()
        with torch.inference_mode():
            gen = vlm.generate(**inputs, max_new_tokens=VLM_MAX_NEW_TOKENS, do_sample=False)
        dt = time.time() - t0
        text = vlm_proc.batch_decode(gen[:, n_in:], skip_special_tokens=True)[0]
        return text, dt, n_in, int(gen.shape[1] - n_in)

    if vlm is None:
        print("No VLM could be loaded: skipping this test")
    else:
        for _, r in sample.iterrows():
            out_json = os.path.join(OUT, "vlm", f"{r.image_id}.json")
            if os.path.exists(out_json):
                continue
            try:
                im = load_rgb(r.local_path)
                text, dt, n_in, n_out = ask(resize_max(im, VLM_MAX_SIDE), VLM_PROMPT)
                log_time("vlm_full_view", r.image_id, dt, tokens_in=n_in, tokens_out=n_out)
                result = {"image_id": r.image_id, "model": VLM_USED,
                          "full": {"raw": text, "parsed": parse_json(text), "seconds": round(dt, 2),
                                   "tokens_in": n_in, "tokens_out": n_out},
                          "tiles": []}
                for box, tile in make_tiles(im):
                    t_text, t_dt, t_in, t_out = ask(resize_max(tile, VLM_MAX_SIDE), TILE_PREFIX + VLM_PROMPT)
                    log_time("vlm_tile", r.image_id, t_dt, tokens_in=t_in, tokens_out=t_out)
                    result["tiles"].append({"box_norm": [round(v, 3) for v in box], "raw": t_text,
                                            "parsed": parse_json(t_text), "seconds": round(t_dt, 2)})
                save_json(result, out_json)
                full_v = (result["full"]["parsed"] or {}).get("damage_visible", "parse_error")
                tile_v = [(t["parsed"] or {}).get("damage_visible", "parse_error") for t in result["tiles"]]
                print(f"{r.image_id}: full={full_v} tiles={tile_v}  ({dt:.1f}s full)")
            except Exception:
                print(f"{r.image_id}: VLM FAILED\n{traceback.format_exc()}")
                free_gpu()
        del vlm
        free_gpu()
""")

md("## 5 · Summary: one panel per image, one table, timings")

code(r"""
def load_opt(path):
    return json.load(open(path)) if os.path.exists(path) else None


def names(parsed):
    if not parsed:
        return []
    return [str(f.get("damage", "?")) for f in parsed.get("findings", []) if isinstance(f, dict)]


rows = []
for _, r in sample.iterrows():
    e1 = load_opt(os.path.join(OUT, "eye1", f"{r.image_id}.json"))
    sm = load_opt(os.path.join(OUT, "sam", f"{r.image_id}.json"))
    vl = load_opt(os.path.join(OUT, "vlm", f"{r.image_id}.json"))
    full_p = (vl or {}).get("full", {}).get("parsed") if vl else None
    tiles_p = [t.get("parsed") for t in (vl or {}).get("tiles", [])] if vl else []
    full_v = (full_p or {}).get("damage_visible", "n/a") if vl else "n/a"
    tile_yes = sum(1 for p in tiles_p if (p or {}).get("damage_visible") == "yes")
    sam_labels = sorted({d["label"] for d in (sm or {}).get("damage", [])})
    rows.append({
        "image_id": r.image_id, "case_folder": r.case,
        "vlm_full": full_v, "vlm_full_findings": "; ".join(names(full_p)),
        "vlm_tiles_yes": f"{tile_yes}/{len(tiles_p)}" if vl else "n/a",
        "zoom_added_damage": bool(vl) and full_v != "yes" and tile_yes > 0,
        "vlm_tile_findings": "; ".join(sorted({n for p in tiles_p for n in names(p)})),
        "sam_damage_labels": ", ".join(sam_labels),
        "eye1_max": round(e1["max"], 3) if e1 else None,
        "eye1_hotspot": e1["hotspot_box_norm"] if e1 else None,
    })
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(OUT, "summary", "summary.csv"), index=False)
pd.set_option("display.max_colwidth", 60)
display(summary.drop(columns=["case_folder"]))

# one panel per image
for _, r in sample.iterrows():
    try:
        panels = [("Original (" + str(r.case)[:40] + ")", resize_max(load_rgb(r.local_path), 1024))]
        for title, p in [("Eye 1 · rarity map", os.path.join(OUT, "eye1", f"{r.image_id}_overlay.jpg")),
                         ("Eye 3 · SAM damage masks", os.path.join(OUT, "sam", f"{r.image_id}_damage.jpg")),
                         ("SAM building parts", os.path.join(OUT, "sam", f"{r.image_id}_parts.jpg"))]:
            if os.path.exists(p):
                panels.append((title, Image.open(p)))
        vl = load_opt(os.path.join(OUT, "vlm", f"{r.image_id}.json"))
        txt = "Eye 2 · VLM (blind)\n\n"
        if vl:
            fp = vl["full"]["parsed"]
            txt += f"FULL VIEW: {(fp or {}).get('damage_visible', 'parse error')}\n"
            for f in (fp or {}).get("findings", [])[:4]:
                if isinstance(f, dict):
                    txt += f"- {f.get('damage')} | {f.get('component')} | {f.get('material')} | {f.get('confidence')}\n  {f.get('visible_evidence', '')}\n"
            txt += "\nZOOMED TILES:\n"
            for k, t in enumerate(vl["tiles"]):
                tp = t["parsed"]
                txt += f"[tile {k}] {(tp or {}).get('damage_visible', 'parse error')}: {', '.join(names(tp))}\n"
        else:
            txt += "(not run)"
        fig, axes = plt.subplots(1, len(panels) + 1, figsize=(5 * (len(panels) + 1), 6),
                                 gridspec_kw={"width_ratios": [1] * len(panels) + [1.3]})
        for ax, (title, img) in zip(axes, panels):
            ax.imshow(img); ax.set_title(title, fontsize=10); ax.axis("off")
        axes[-1].axis("off")
        axes[-1].text(0, 1, wrap(txt, 62), va="top", ha="left", fontsize=8.5, family="monospace")
        fig.suptitle(r.image_id, fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "summary", f"{r.image_id}_panel.jpg"), dpi=85)
        plt.close(fig)
    except Exception:
        print(r.image_id, "panel failed", traceback.format_exc()[-300:])

# timings
if os.path.exists(TIMINGS_CSV):
    tm = pd.read_csv(TIMINGS_CSV, on_bad_lines="skip")
    agg = tm.groupby("stage")["seconds"].agg(["count", "mean", "median", "max"]).round(2)
    agg["peak_gpu_gb_max"] = tm.groupby("stage")["peak_gpu_gb"].max()
    agg.to_csv(os.path.join(OUT, "summary", "timing_summary.csv"))
    display(agg)
RUN_INFO["finished"] = datetime.datetime.now().isoformat()
save_json(RUN_INFO, os.path.join(OUT, "run_info.json"))
print("\nAll results in:", OUT)
""")

md("""
## 6 · How to judge the results (10 minutes, in the morning)
Open `MyDrive/bryclabs_runs/gonogo_v1/summary/` and go through the `*_panel.jpg` files. For each image note:

1. **Eye 1:** is the damage among the hottest areas? (yes / partly / no; was clutter hotter?)
2. **SAM 3 damage masks:** is the damage outlined with the right label? Any false masks on wood grain, grout, shadows?
3. **SAM parts:** are wall / floor / pipe etc. outlined correctly? (needed to measure the component)
4. **VLM full view:** correct? Any invented damage?
5. **VLM tiles:** did zooming find damage the full view missed (`zoom_added_damage` column)? Any new hallucinations?
6. **Timing:** `timing_summary.csv` → seconds per image per eye on the T4.

**Go / no-go rule of thumb:** an eye is *go* if it points at the real damage in at least about half the damaged images without flooding clean areas. Weak eyes become tie-breakers or are cut.
""")

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open("CF_Hack_BrycLabs_1.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("written", len(cells), "cells")
