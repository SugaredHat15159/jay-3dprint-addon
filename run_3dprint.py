"""JAY 3D Print Addon — picture / sketch -> printable STL, on the CPU.

Pipeline (one job at a time, low CPU priority so voice stays snappy):
  1. image in   from the PC app (clipboard), the dashboard, or HTTP
  2. sketch     optional: line art -> shaded picture via the imagegen addon (/lineart)
  3. cut out    background removal (rembg), skipped if the image already has transparency
  4. shape      Hunyuan3D-2mini Turbo (shape only, no texture) -> raw mesh
  5. clean up   floaters off, normals fixed, holes filled, Z-up, flat base, scaled to mm
  6. out        STL + GLB + preview PNG, served over HTTP; the PC that asked downloads it

MQTT contract:
  subscribes: skill/3dprint/request   voice intents (via JAY NLP)
              skill/3dprint/job       an image to convert (from the PC app)
              skill/3dprint/config/set
              pc/status/+             which PC you used last (retained heartbeats)
  publishes:  tts/request, skill/3dprint/state (retained), pc/command/<pc>

HTTP (PRINT3D_HTTP_PORT, default 8139):
  GET  /config                 current settings
  POST /config                 change settings (JSON)
  POST /convert?mode=&height_mm=&machine=&name=   raw image body -> {"ok", "job"}
  GET  /jobs                   recent jobs
  GET  /jobs/<id>              one job
  POST /jobs/<id>/cancel
  POST /jobs/<id>/delete       remove a finished job and its files
  POST /jobs/clear             remove every finished / failed / cancelled job
  GET  /files/<id>.stl | <id>.glb | <id>_preview.png | <id>_input.png

Author: SugaredHat15159
"""
import base64
import glob
import io
import json
import logging
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

THREADS = int(os.getenv("PRINT3D_THREADS", "6"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(THREADS))
os.environ.setdefault("U2NET_HOME", "/root/.cache/u2net")

import paho.mqtt.client as mqtt  # noqa: E402

import meshtools  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("3dprint-addon")

MQTT_HOST = os.getenv("MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
SKILL = os.getenv("PRINT3D_SKILL_TOPIC", "3dprint")
HTTP_PORT = int(os.getenv("PRINT3D_HTTP_PORT", "8139"))
HOST_ADDR = os.getenv("PRINT3D_HOST_ADDR", "100.119.255.57")
OUT_DIR = os.getenv("PRINT3D_OUT_DIR", "/app/data/out")
KEEP_DAYS = float(os.getenv("PRINT3D_KEEP_DAYS", "14"))
DEFAULT_PC = os.getenv("DEFAULT_PC", "laptop")
IMAGEGEN_BASE = os.getenv("IMAGEGEN_BASE", "http://127.0.0.1:8137")
# cutout-model-v1: background-removal models (rembg). "auto" = anime for sketch mode, general otherwise.
CUTOUTS = {
    "general": {"label": "General (u2net)", "session": "u2net"},
    "anime": {"label": "Anime / drawings (isnet-anime)", "session": "isnet-anime"},
    "best": {"label": "Best, slower (BiRefNet)", "session": "birefnet-general"},
}

# model-switch-v1: pick on the dashboard; switching takes effect on the next job
MODELS = {
    "mini": {"label": "Fast (2mini, 0.6B)", "repo": "tencent/Hunyuan3D-2mini",
             "subfolder": "hunyuan3d-dit-v2-mini-turbo", "note": "about 4-6 min a model"},
    "full": {"label": "Better (2.0, 1.1B)", "repo": "tencent/Hunyuan3D-2",
             "subfolder": "hunyuan3d-dit-v2-0-turbo", "note": "about 2x slower; first use downloads ~5 GB"},
    # online-trellis-v1: Microsoft's free TRELLIS.2 demo on Hugging Face (picture leaves the house).
    "online": {"label": "Best: online (TRELLIS.2 / Hunyuan3D-2.1, free)", "engine": "online",
               "note": "picture is sent to Hugging Face; tries TRELLIS.2 (needs HF PRO), then Hunyuan3D-2.1; "
                       "falls back to Better",
               "fallback": "full"},
    # max-quality-v1: the full model without the turbo shortcut, many real steps, finest detail.
    "max": {"label": "Max quality (2.0, 30 steps)", "repo": "tencent/Hunyuan3D-2",
            "subfolder": "hunyuan3d-dit-v2-0", "note": "slowest, roughly 30-60 min a model; first use downloads ~5 GB",
            "steps": 30, "octree": 512, "solid_res": 400, "sketch_steps": 20, "chunks": 20000},
}
_env_model = os.getenv("PRINT3D_MODEL", "")
ONLINE_PY = os.getenv("PRINT3D_ONLINE_PY", "/opt/hf/bin/python")
ONLINE_TIMEOUT = int(os.getenv("PRINT3D_ONLINE_TIMEOUT", "900"))
DEFAULT_MODEL = os.getenv("PRINT3D_MODEL_KEY") or ("full" if _env_model.rstrip("/").endswith("Hunyuan3D-2") else "mini")
if DEFAULT_MODEL not in MODELS:
    DEFAULT_MODEL = "mini"
NICE = int(os.getenv("PRINT3D_NICE", "15"))
UNLOAD_AFTER_S = int(os.getenv("PRINT3D_UNLOAD_AFTER", "1800"))
MAX_QUEUE = int(os.getenv("PRINT3D_MAX_QUEUE", "5"))
MAX_UPLOAD = 25 * 1024 * 1024
STUB = os.getenv("PRINT3D_STUB", "0").lower() in ("1", "true", "yes")   # test mode: no AI model
SKETCH_PROMPT = os.getenv(
    "PRINT3D_SKETCH_PROMPT",
    "full body character figure, clean colors, soft studio shading, 3d render, plain white background")
STATE_PATH = os.path.join(os.path.dirname(OUT_DIR.rstrip("/")) or "/app/data", "jobs.json")
CONFIG_PATH = os.path.join(os.path.dirname(OUT_DIR.rstrip("/")) or "/app/data", "config.json")
os.makedirs(OUT_DIR, exist_ok=True)

# ── settings (persisted, changeable live from the dashboard) ────────────────
CFG_LOCK = threading.Lock()
CFG = {
    "height_mm": float(os.getenv("PRINT3D_HEIGHT_MM", "100")),
    "steps": int(os.getenv("PRINT3D_STEPS", "5")),            # turbo model: 5 is plenty
    "octree": int(os.getenv("PRINT3D_OCTREE", "256")),        # mesh detail: 256 fast, 384 finer
    "max_faces": int(os.getenv("PRINT3D_MAX_FACES", "200000")),
    "base_cut": float(os.getenv("PRINT3D_BASE_CUT", "0.015")),
    "remove_bg": True,
    "cutout": os.getenv("PRINT3D_CUTOUT", "auto"),       # cutout-model-v1: auto | general | anime | best | off
    "model": DEFAULT_MODEL,
    "solid": os.getenv("PRINT3D_SOLID", "true").lower() in ("1", "true", "yes"),   # make-solid-v1
    "solid_res": int(os.getenv("PRINT3D_SOLID_RES", "320")),
    "smooth": int(os.getenv("PRINT3D_SMOOTH", "1")),        # smooth-v1: 0 off, 1 light, 2 medium, 3 strong
}
LIMITS = {"height_mm": (10.0, 400.0), "steps": (3, 30), "octree": (128, 512),
          "max_faces": (20000, 1000000), "base_cut": (0.0, 0.08), "solid_res": (128, 512),
          "smooth": (0, 3)}


def load_config():
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            saved = json.load(f)
        apply_config(saved, save=False)
    except FileNotFoundError:
        pass
    except Exception as e:
        log.warning("config load failed (%s), using defaults", e)


def apply_config(patch, save=True):
    with CFG_LOCK:
        for k, (lo, hi) in LIMITS.items():
            if k in patch and patch[k] not in (None, ""):
                try:
                    v = type(CFG[k])(float(patch[k]))
                    CFG[k] = max(type(CFG[k])(lo), min(type(CFG[k])(hi), v))
                except (TypeError, ValueError):
                    pass
        if "remove_bg" in patch and patch["remove_bg"] is not None:
            CFG["remove_bg"] = bool(patch["remove_bg"])
        if patch.get("cutout") in CUTOUTS or patch.get("cutout") in ("auto", "off"):
            CFG["cutout"] = patch["cutout"]
            CFG["remove_bg"] = patch["cutout"] != "off"
        if "solid" in patch and patch["solid"] is not None:
            CFG["solid"] = bool(patch["solid"])
        if patch.get("model") in MODELS:
            CFG["model"] = patch["model"]
        if save:
            try:
                tmp = CONFIG_PATH + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(CFG, f)
                os.replace(tmp, CONFIG_PATH)
            except Exception as e:
                log.warning("config save failed: %s", e)
    publish_state()
    return config_snapshot()


def config_snapshot():
    with CFG_LOCK:
        snap = dict(CFG)
    snap["cutouts"] = [{"key": "auto", "label": "Auto (anime for sketches)"}] + \
        [{"key": k, "label": v["label"]} for k, v in CUTOUTS.items()] + [{"key": "off", "label": "Off (picture is already cut out)"}]
    snap.update({"models": [{"key": k, "label": v["label"], "note": v["note"]} for k, v in MODELS.items()],
                 "model_label": "stub (test mode)" if STUB else MODELS[snap["model"]]["label"],
                 "loaded": _pipe_key, "threads": THREADS, "skill": SKILL, "pcs": online_pcs()})
    return snap


def online_pcs():
    with PCS_LOCK:
        return sorted(n for n, p in PCS.items()
                      if p.get("status") == "online" and time.time() - float(p.get("ts") or 0) < 150)


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


# ── which PC you used last (same rule as pc-router) ─────────────────────────
PCS, PCS_LOCK = {}, threading.Lock()


def active_pc():
    with PCS_LOCK:
        live = [(float(p.get("idle_s") or 1e9) + (time.time() - float(p.get("ts") or 0)), n)
                for n, p in PCS.items()
                if p.get("status") == "online" and time.time() - float(p.get("ts") or 0) < 150]
    return min(live)[1] if live else None


def resolve_pc(word, origin=None):
    w = (word or "").strip().lower()
    if w in ("", "pc", "computer", "my pc", "my computer"):
        return origin or active_pc() or DEFAULT_PC
    with PCS_LOCK:
        names = list(PCS)
    for n in names:
        if w == n or (len(w) > 2 and (w in n or n in w)):
            return n
    return w


# ── speech helpers ──────────────────────────────────────────────────────────
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "twenty five": 25,
              "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
              "a hundred": 100, "one hundred": 100, "hundred": 100, "two hundred": 200}
def parse_height_mm(text):
    """'10 cm tall', 'four inches', '120mm high' -> mm, or None."""
    t = (text or "").lower()
    for w in sorted(_NUM_WORDS, key=len, reverse=True):
        t = re.sub(rf"\b{w}\b", str(_NUM_WORDS[w]), t)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(millimet(?:er|re)s?|mm|centimet(?:er|re)s?|cm|inch(?:es)?|in\b|\")", t)
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2)
    if unit.startswith("millimet") or unit == "mm":
        k = 1.0
    elif unit.startswith("centimet") or unit == "cm":
        k = 10.0
    else:
        k = 25.4
    mm = val * k
    return mm if 5 <= mm <= 1000 else None


def parse_mode(text):
    return "sketch" if re.search(r"\b(?:sketch|sketches|drawing|drew|doodle|line\s*art|lineart)\b",
                                 text or "", re.I) else "photo"


def spoken_mm(mm):
    mm = float(mm)
    return f"{mm / 10:g} centimetres" if mm >= 10 and abs(mm / 10 - round(mm / 10)) < 0.05 else f"{mm:g} millimetres"


# ── jobs ────────────────────────────────────────────────────────────────────
JOBS = {}                       # id -> job dict (recent, persisted)
JOBS_LOCK = threading.Lock()
QUEUE = deque()
QUEUE_CV = threading.Condition()
ID_RX = re.compile(r"^p3d_[0-9a-f]{10}$")


class Cancelled(Exception):
    pass


def _public(job):
    keys = ("id", "status", "stage", "progress", "mode", "height_mm", "machine", "created", "started", "seed", "version",
            "finished", "error", "info", "filename", "source")
    out = {k: job.get(k) for k in keys}
    out["model"] = job.get("model_key")
    if job.get("status") == "done":
        out.update(urls(job["id"]))
    out["input_url"] = f"http://{HOST_ADDR}:{HTTP_PORT}/files/{job['id']}_input.png"
    return out


def urls(jid):
    base = f"http://{HOST_ADDR}:{HTTP_PORT}/files/{jid}"
    return {"stl_url": base + ".stl", "glb_url": base + ".glb", "preview_url": base + "_preview.png"}


def save_jobs():
    with JOBS_LOCK:
        data = [dict(j) for j in JOBS.values()]
    for j in data:
        j.pop("cancel", None)
    try:
        tmp = STATE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data[-50:], f)
        os.replace(tmp, STATE_PATH)
    except Exception as e:
        log.warning("jobs save failed: %s", e)


def load_jobs():
    try:
        with open(STATE_PATH, encoding="utf-8") as f:
            for j in json.load(f):
                if j.get("status") not in ("done", "error", "cancelled"):
                    j.update(status="error", error="interrupted by a restart", stage="")
                JOBS[j["id"]] = j
    except FileNotFoundError:
        pass
    except Exception as e:
        log.warning("jobs load failed: %s", e)


def recent(n=10):
    with JOBS_LOCK:
        js = sorted(JOBS.values(), key=lambda j: j.get("created") or 0, reverse=True)[:n]
        return [_public(j) for j in js]


def set_job(job, **kw):
    with JOBS_LOCK:
        job.update(kw)
    publish_state()


def new_job(image_bytes, mode="photo", height_mm=None, machine=None, source=None, name=None, seed=None,
            version=None):
    with QUEUE_CV:
        if len(QUEUE) >= MAX_QUEUE:
            raise OverflowError("queue full")
    from PIL import Image, ImageOps
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img)
        img.load()
    except Exception:
        raise ValueError("that isn't an image I can read")
    if max(img.size) > 1536:
        img.thumbnail((1536, 1536), Image.LANCZOS)
    jid = "p3d_" + uuid.uuid4().hex[:10]
    img.save(os.path.join(OUT_DIR, jid + "_input.png"))
    with CFG_LOCK:
        h = float(height_mm) if height_mm else CFG["height_mm"]
    h = max(LIMITS["height_mm"][0], min(LIMITS["height_mm"][1], h))
    clean = re.sub(r"[^\w -]", "", (name or "")).strip().replace(" ", "-")[:40]
    stamp = time.strftime("%Y%m%d-%H%M")
    job = {"id": jid, "status": "queued", "stage": "waiting", "progress": 0.0,
           "mode": "sketch" if mode == "sketch" else "photo", "height_mm": round(h, 1),
           "machine": machine or None, "source": source, "created": time.time(),
           "started": None, "finished": None, "error": None, "info": None,
           "filename": f"jay-3d-{clean or stamp}{f'-v{version}' if version else ''}.stl", "cancel": False,
           "seed": int(seed) if seed is not None else 1234, "version": version}
    with JOBS_LOCK:
        JOBS[jid] = job
        while len(JOBS) > 50:
            oldest = min(JOBS.values(), key=lambda j: j.get("created") or 0)
            JOBS.pop(oldest["id"], None)
    with QUEUE_CV:
        QUEUE.append(jid)
        ahead = len(QUEUE) - 1 + (1 if _busy.is_set() else 0)
        QUEUE_CV.notify()
    save_jobs()
    publish_state()
    log.info("job %s queued (mode=%s, %.0fmm, pc=%s, ahead=%d)", jid, job["mode"], h, machine, ahead)
    return job, ahead


def cancel_job(jid):
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if not job or job["status"] in ("done", "error", "cancelled"):
            return False
        job["cancel"] = True
    with QUEUE_CV:
        if jid in QUEUE:
            QUEUE.remove(jid)
            with JOBS_LOCK:
                job.update(status="cancelled", stage="", finished=time.time())
    save_jobs()
    publish_state()
    return True


def delete_job(jid):
    """Remove a finished / failed / cancelled job and all its files."""
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if not job or job.get("status") in ("working", "queued"):
            return False
        JOBS.pop(jid, None)
    for f in glob.glob(os.path.join(OUT_DIR, jid + "*")):
        try:
            os.remove(f)
        except OSError:
            pass
    save_jobs()
    publish_state()
    log.info("deleted job %s", jid)
    return True


def clear_jobs():
    with JOBS_LOCK:
        ids = [j for j, v in JOBS.items() if v.get("status") not in ("working", "queued")]
    return sum(1 for jid in ids if delete_job(jid))


# ── the model ───────────────────────────────────────────────────────────────
_pipe = None
_pipe_key = None              # which MODELS entry is resident
_pipe_lock = threading.Lock()
_last_used = 0.0
_rembg = {}                   # cut-out model name -> rembg session
_busy = threading.Event()


def load_pipe(key=None):
    global _pipe, _pipe_key
    with CFG_LOCK:
        key = key or CFG["model"]
    with _pipe_lock:
        if _pipe is not None and _pipe_key == key:
            return _pipe
        if _pipe is not None:                          # switching model: drop the old one first
            log.info("Switching shape model %s -> %s", _pipe_key, key)
            _pipe, _pipe_key = None, None
            import gc
            gc.collect()
        import torch
        torch.set_num_threads(THREADS)
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        spec = MODELS[key]
        log.info("Loading %s/%s on CPU (first use downloads the weights)...", spec["repo"], spec["subfolder"])
        t0 = time.time()
        p = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            spec["repo"], subfolder=spec["subfolder"], use_safetensors=False,
            device="cpu", dtype=torch.float32)
        try:
            # much faster mesh decoding; max keeps its own full-quality VAE instead of the turbo one
            p.enable_flashvdm(topk_mode="merge", replace_vae=not spec.get("steps"))
        except Exception as e:
            log.warning("flashvdm unavailable (%s); using the standard decoder", e)
        p.to(device="cpu", dtype=torch.float32)       # flashvdm reloads the VAE in fp16; undo that
        _pipe, _pipe_key = p, key
        log.info("Shape model ready in %.0fs", time.time() - t0)
        publish_state()
        return _pipe


def unload_if_idle():
    global _pipe, _pipe_key, _rembg
    if _pipe is None or _busy.is_set() or time.time() - _last_used < UNLOAD_AFTER_S:
        return
    with _pipe_lock:
        _pipe, _pipe_key = None, None
        _rembg.clear()
    import gc
    gc.collect()
    log.info("Shape model unloaded after %d min idle (frees RAM)", UNLOAD_AFTER_S // 60)
    publish_state()


def remove_background(img, mode="photo"):
    """RGBA cut-out. Keeps an existing alpha channel if the image already has one.
    Returns (rgba, which cut-out model ran or None)."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        a = rgba.getchannel("A")
        if a.getextrema()[0] < 200 and sum(a.histogram()[:128]) > 0.03 * a.width * a.height:
            return rgba, None
    rgb = img.convert("RGB")
    with CFG_LOCK:
        choice = CFG.get("cutout") or "auto"
        if not CFG["remove_bg"]:
            choice = "off"
    if choice == "off":
        return rgb.convert("RGBA"), None
    if choice == "auto":
        choice = "anime" if mode == "sketch" else "general"
    name = CUTOUTS.get(choice, CUTOUTS["general"])["session"]
    try:
        from rembg import new_session, remove
        if name not in _rembg:
            log.info("loading cut-out model %s (first use downloads it)", name)
            _rembg[name] = new_session(name)
        out = remove(rgb, session=_rembg[name], bgcolor=[255, 255, 255, 0]).convert("RGBA")
        return out, choice
    except Exception as e:
        log.warning("background removal (%s) failed (%s); using the whole picture", name, e)
        return rgb.convert("RGBA"), None


def sketch_to_picture(img, job):
    """Line art -> shaded picture using the imagegen addon's ControlNet-lineart endpoint."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG")
    with CFG_LOCK:
        sk_steps = MODELS.get(CFG["model"], {}).get("sketch_steps", 8)
    qs = urllib.parse.urlencode({"prompt": SKETCH_PROMPT, "steps": sk_steps})
    req = urllib.request.Request(f"{IMAGEGEN_BASE}/lineart?{qs}", data=buf.getvalue(), method="POST")
    req.add_header("Content-Type", "application/octet-stream")
    from PIL import Image
    with urllib.request.urlopen(req, timeout=1200) as r:
        out = Image.open(io.BytesIO(r.read()))
        out.load()
    out.save(os.path.join(OUT_DIR, job["id"] + "_shaded.png"))
    return out


def stub_shape(job, progress):
    for i in range(5):
        if job.get("cancel"):
            raise Cancelled()
        time.sleep(0.2)
        progress(i + 1, 5)
    return meshtools.demo_figure()


def crop_to_subject(rgba, pad=0.08, max_side=1024):
    """Square crop around the cut-out with a little margin, at most max_side px."""
    from PIL import Image
    box = rgba.getchannel("A").point(lambda a: 255 if a > 20 else 0).getbbox()
    if not box:
        return rgba
    x0, y0, x1, y1 = box
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * pad))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    canvas.paste(rgba.crop((cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side)), (0, 0))
    if side > max_side:
        canvas = canvas.resize((max_side, max_side), Image.LANCZOS)
    return canvas


def run_online(img_rgba, job, progress, notes=None):
    """TRELLIS.2 on Hugging Face's free GPUs via trellis_online.py (its own venv)."""
    import subprocess
    import trimesh
    jid = job["id"]
    src = os.path.join(OUT_DIR, jid + "_sent.png")
    crop_to_subject(img_rgba).save(src)
    out = os.path.join(OUT_DIR, jid + "_online.glb")
    with CFG_LOCK:
        octree = int(CFG["octree"])                   # the dashboard's Detail setting drives the online demo too
    progress(1, 3)
    p = subprocess.Popen([ONLINE_PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "trellis_online.py"),
                          src, out, "--seed", str(job.get("seed") or 1234), "--octree", str(octree)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t0 = time.time()
    while p.poll() is None:
        if job.get("cancel"):
            p.kill()
            raise Cancelled()
        if time.time() - t0 > ONLINE_TIMEOUT:
            p.kill()
            raise RuntimeError("the online demo took too long")
        progress(2, 3)
        time.sleep(2)
    lines = [ln for ln in (p.stdout.read() or "").splitlines() if ln.startswith("{")]
    res = json.loads(lines[-1]) if lines else {"ok": False, "error": (p.stderr.read() or "no answer")[-300:]}
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "online demo failed")
    progress(3, 3)
    used = (res.get("space") or "").split("/")[-1]
    if "used 256" in (res.get("endpoint") or ""):
        notes is not None and notes.append("high detail ran past the free GPU slot; used normal detail")
    job["online_model"] = used
    if notes is not None:
        notes.append(f"online: {used}" + (f" (skipped {'; '.join(res['skipped'])[:160]})" if res.get("skipped") else ""))
    return trimesh.load(out, force="scene")


def run_shape(img_rgba, job, progress, notes=None):
    if STUB:
        return stub_shape(job, progress)
    import torch
    with CFG_LOCK:
        job["model_key"] = CFG["model"]
    spec = MODELS[job["model_key"]]
    if spec.get("engine") == "online":
        try:
            return run_online(img_rgba, job, progress, notes)
        except Cancelled:
            raise
        except Exception as e:
            log.warning("online TRELLIS.2 failed (%s); falling back to %s", e, spec.get("fallback"))
            if notes is not None:
                notes.append(f"online unavailable ({str(e)[:120]}); made with {spec.get('fallback')} instead")
            job["model_key"] = spec.get("fallback", "full")
    pipe = load_pipe(job["model_key"])
    spec = MODELS[job["model_key"]]
    with CFG_LOCK:
        steps = spec.get("steps") or CFG["steps"]            # turbo models want ~5; max uses 30
        octree = max(CFG["octree"], spec.get("octree", 0))

    def cb(i, t, outputs):
        if job.get("cancel"):
            raise Cancelled()
        progress(i + 1, steps)

    with torch.no_grad():
        out = pipe(image=img_rgba, num_inference_steps=steps, octree_resolution=octree,
                   num_chunks=spec.get("chunks", 8000), generator=torch.manual_seed(int(job.get("seed") or 1234)), output_type="trimesh",
                   callback=cb, callback_steps=1, enable_pbar=False)
    mesh = out[0] if isinstance(out, (list, tuple)) else out
    if isinstance(mesh, (list, tuple)):
        mesh = mesh[0]
    if mesh is None:
        raise RuntimeError("the model couldn't find a shape in that picture")
    return mesh


def process(job):
    global _last_used
    from PIL import Image
    jid = job["id"]
    t0 = time.time()
    set_job(job, status="working", stage="reading the picture", progress=0.02, started=t0)
    notify_pc(job, "working")
    img = Image.open(os.path.join(OUT_DIR, jid + "_input.png"))
    img.load()
    sketch = job["mode"] == "sketch"
    notes = []
    if sketch:
        set_job(job, stage="shading the sketch", progress=0.05)
        try:
            img = sketch_to_picture(img, job)
        except Exception as e:
            log.warning("sketch shading failed (%s); using the raw sketch", e)
            why = "imagegen's safety filter blocked it" if "403" in str(e) else \
                "imagegen isn't reachable" if "refused" in str(e).lower() else "imagegen errored"
            notes.append(f"sketch shading skipped ({why}); used the raw sketch")
    if job.get("cancel"):
        raise Cancelled()
    base = 0.30 if sketch else 0.05
    set_job(job, stage="cutting out the background", progress=base)
    rgba, cut = remove_background(img, job["mode"])
    if cut:
        notes.append(f"cut-out: {cut}")
    rgba.save(os.path.join(OUT_DIR, jid + "_cutout.png"))
    if job.get("cancel"):
        raise Cancelled()

    with CFG_LOCK:
        want = CFG["model"]
    first = "sending it to TRELLIS.2 online" if MODELS.get(want, {}).get("engine") == "online" else \
        "loading the 3D model" if _pipe_key != want else "building the shape"
    set_job(job, stage="building the shape" if STUB else first,
            progress=base + 0.05)
    span = 0.85 - (base + 0.05)

    def progress(i, n):
        set_job(job, stage=f"building the shape ({i}/{n})", progress=round(base + 0.05 + span * 0.7 * i / n, 3))

    raw = run_shape(rgba, job, progress, notes)
    _last_used = time.time()
    if job.get("cancel"):
        raise Cancelled()

    set_job(job, stage="cleaning up the mesh for printing", progress=0.88)
    with CFG_LOCK:
        max_faces, base_cut = CFG["max_faces"], CFG["base_cut"]
        solid, solid_res, smooth = CFG["solid"], CFG["solid_res"], CFG["smooth"]
        solid_res = max(solid_res, MODELS.get(job.get("model_key") or CFG["model"], {}).get("solid_res", 0))
        if job.get("online_model"):                    # online-detail-v1: finer rebuild + more faces kept
            solid_res, max_faces = max(solid_res, 384), max(max_faces, 350_000)
    if solid:
        set_job(job, stage="making it one solid printable piece", progress=0.9)
    mesh, info = meshtools.prepare_for_print(raw, job["height_mm"], max_faces=max_faces, base_cut=base_cut,
                                             solid=solid, solid_res=solid_res, smooth=smooth)
    info["model"] = "stub" if STUB else job.get("online_model") or job.get("model_key") or CFG["model"]
    stl = os.path.join(OUT_DIR, jid + ".stl")
    mesh.export(stl)
    try:
        mesh.export(os.path.join(OUT_DIR, jid + ".glb"))
    except Exception as e:
        log.warning("glb export failed: %s", e)
    set_job(job, stage="rendering a preview", progress=0.96)
    try:
        meshtools.render_preview(mesh, 512).save(os.path.join(OUT_DIR, jid + "_preview.png"))
    except Exception as e:
        log.warning("preview failed: %s", e)
    info["seconds"] = int(time.time() - t0)
    if notes:
        info["notes"] = notes
    set_job(job, status="done", stage="", progress=1.0, finished=time.time(), info=info)
    log.info("job %s done in %ds: %s", jid, info["seconds"], info)


def worker():
    try:
        os.nice(NICE)              # stay behind wakeword / speech-to-text for CPU time
    except Exception:
        pass
    while True:
        with QUEUE_CV:
            while not QUEUE:
                QUEUE_CV.wait(timeout=60)
                if not QUEUE:
                    unload_if_idle()
            jid = QUEUE.popleft()
        with JOBS_LOCK:
            job = JOBS.get(jid)
        if not job or job.get("cancel"):
            continue
        _busy.set()
        try:
            process(job)
            notify_pc(job, "done")
            speak_done(job)
        except Cancelled:
            set_job(job, status="cancelled", stage="", finished=time.time())
            notify_pc(job, "cancelled")
            publish_tts("Cancelled the 3D model.", job.get("source"))
        except Exception as e:
            log.exception("job %s failed: %s", jid, e)
            set_job(job, status="error", stage="", finished=time.time(), error=str(e)[:300])
            notify_pc(job, "error")
            publish_tts("Sorry, the 3D model didn't work out. " + friendly_error(e), job.get("source"))
        finally:
            _busy.clear()
            save_jobs()
            publish_state()


def friendly_error(e):
    s = str(e).lower()
    if "memory" in s:
        return "The server ran out of memory."
    if "couldn't find a shape" in s:
        return "I couldn't find a clear object in that picture."
    return "Check the 3D Print page for details."


def reaper_loop():
    while True:
        time.sleep(3600)
        cutoff = time.time() - KEEP_DAYS * 86400
        for f in glob.glob(os.path.join(OUT_DIR, "p3d_*")):
            try:
                if os.path.getmtime(f) < cutoff:
                    os.remove(f)
            except OSError:
                pass
        with JOBS_LOCK:
            for jid in [j for j, v in JOBS.items() if (v.get("created") or 0) < cutoff]:
                JOBS.pop(jid, None)
        save_jobs()


# ── MQTT ────────────────────────────────────────────────────────────────────
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="jay-3dprint-addon")


def publish_tts(text, source=None):
    payload = {"text": text}
    if source:
        payload["source"] = source
    client.publish("tts/request", json.dumps(payload), qos=1)


def publish_state():
    try:
        with QUEUE_CV:
            q = len(QUEUE)
        cur = None
        with JOBS_LOCK:
            for j in JOBS.values():
                if j.get("status") == "working":
                    cur = _public(j)
        payload = {"skill": SKILL, "timestamp": utc_now_iso(), "status": "working" if cur else "idle",
                   "current": cur, "queued": q, "loaded": _pipe_key or ("stub" if STUB else None),
                   "recent": recent(8)}
        client.publish(f"skill/{SKILL}/state", json.dumps(payload), qos=1, retain=True)
    except Exception as e:
        log.debug("state publish failed: %s", e)


def notify_pc(job, status):
    """Tell the PC that asked (if any) how its model is doing; on 'done' it downloads the STL."""
    pc = job.get("machine")
    if not pc:
        return
    msg = {"action": "print3d_result", "status": status, "id": job["id"],
           "filename": job.get("filename"), "mode": job.get("mode"), "height_mm": job.get("height_mm")}
    if status == "done":
        msg.update(urls(job["id"]))
        msg["info"] = job.get("info")
    elif status == "error":
        msg["message"] = job.get("error")
    client.publish(f"pc/command/{pc}", json.dumps(msg), qos=1)


def speak_done(job):
    info = job.get("info") or {}
    where = f". I've sent the STL to the {job['machine']}" if job.get("machine") else ""
    extra = "" if info.get("watertight", True) else \
        " It has a few gaps, so let your slicer repair it."
    publish_tts(f"Your 3D model is ready{where}. It's {spoken_mm(job['height_mm'])} tall.{extra}",
                job.get("source"))


def handle_voice(req):
    intent = req.get("intent") or ""
    text = req.get("text") or ""
    data = req.get("data") or {}
    source = req.get("source")
    origin = req.get("name") if source == "pc" else None

    if intent == "print3d_status":
        with JOBS_LOCK:
            working = [j for j in JOBS.values() if j["status"] == "working"]
            last = sorted(JOBS.values(), key=lambda j: j.get("created") or 0)[-1:] if JOBS else []
        with QUEUE_CV:
            q = len(QUEUE)
        if working:
            j = working[0]
            more = f" and {q} more waiting" if q else ""
            publish_tts(f"Your 3D model is {int((j.get('progress') or 0) * 100)} percent done, "
                        f"{j.get('stage') or 'working'}{more}.", source)
        elif q:
            publish_tts(f"{q} 3D model{'s are' if q > 1 else ' is'} waiting to start.", source)
        elif last and last[0]["status"] == "done":
            publish_tts("Your last 3D model is finished. It's on the 3D Print page.", source)
        else:
            publish_tts("Nothing is being made right now.", source)
        return

    if intent == "print3d_cancel":
        with JOBS_LOCK:
            live = [j["id"] for j in JOBS.values() if j["status"] in ("working", "queued")]
        n = sum(1 for jid in live if cancel_job(jid))
        if not n:
            publish_tts("There's no 3D model being made.", source)
        elif not any(JOBS.get(j, {}).get("status") == "working" for j in live):
            publish_tts("Cancelled.", source)
        else:
            publish_tts("Stopping the 3D model.", source)
        return

    if intent == "print3d_resend":
        with JOBS_LOCK:
            done = sorted((j for j in JOBS.values() if j["status"] == "done"),
                          key=lambda j: j.get("finished") or 0)
        if not done:
            publish_tts("I haven't made any 3D models yet.", source)
            return
        job = dict(done[-1])
        job["machine"] = resolve_pc(data.get("machine"), origin)
        notify_pc(job, "done")
        publish_tts(f"Sent your last STL to the {job['machine']}.", source)
        return

    # print3d_clipboard: ask the PC to send its clipboard picture in
    pc = resolve_pc(data.get("machine"), origin)
    msg = {"action": "print3d_clipboard", "mode": parse_mode(text), "from": "jay"}
    h = parse_height_mm(text)
    if h:
        msg["height_mm"] = h
    client.publish(f"pc/command/{pc}", json.dumps(msg), qos=1)
    log.info("asked %s for its clipboard (%s)", pc, msg)


def handle_job(p):
    """A picture sent by the PC app: {"image": b64, "name": pc, "mode", "height_mm", "label"}."""
    pc = (p.get("name") or "").strip() or None
    try:
        raw = base64.b64decode(p.get("image") or "", validate=False)
        if not raw:
            raise ValueError("no picture came through")
        job, ahead = new_job(raw, p.get("mode") or "photo", p.get("height_mm"), machine=pc,
                             source=p.get("source") or "pc", name=p.get("label"))
    except OverflowError:
        publish_tts("I've already got a few 3D models queued. Try again once they're done.", "pc")
        return
    except Exception as e:
        publish_tts(f"I couldn't use that picture. {e}", "pc")
        return
    notify_pc(job, "queued")
    wait = " It'll start after the one I'm working on." if ahead else ""
    kind = "sketch" if job["mode"] == "sketch" else "picture"
    publish_tts(f"Making a 3D model from your {kind}, {spoken_mm(job['height_mm'])} tall.{wait} "
                "It takes a few minutes. I'll tell you when the STL is ready.", job.get("source"))


def on_connect(c, userdata, flags, reason_code, properties):
    log.info("Connected to MQTT %s:%s", MQTT_HOST, MQTT_PORT)
    c.subscribe([(f"skill/{SKILL}/request", 1), (f"skill/{SKILL}/job", 1),
                 (f"skill/{SKILL}/config/set", 1), ("pc/status/+", 1)])
    publish_state()


def on_message(c, userdata, msg):
    try:
        if msg.topic.startswith("pc/status/"):
            p = json.loads(msg.payload or b"{}")
            n = msg.topic.split("/", 2)[2].strip().lower()
            if isinstance(p, dict) and n:
                with PCS_LOCK:
                    PCS[n] = p
            return
        payload = json.loads(msg.payload.decode() or "{}")
        if msg.topic == f"skill/{SKILL}/request":
            threading.Thread(target=handle_voice, args=(payload,), daemon=True).start()
        elif msg.topic == f"skill/{SKILL}/job":
            threading.Thread(target=handle_job, args=(payload,), daemon=True).start()
        elif msg.topic == f"skill/{SKILL}/config/set":
            apply_config(payload)
    except Exception as e:
        log.exception("on_message %s: %s", msg.topic, e)


# ── HTTP ────────────────────────────────────────────────────────────────────
_CT = {".stl": "model/stl", ".glb": "model/gltf-binary", ".png": "image/png"}
FILE_RX = re.compile(r"^(p3d_[0-9a-f]{10})(\.stl|\.glb|_preview\.png|_input\.png|_cutout\.png|_shaded\.png)$")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/config":
            return self._json(config_snapshot())
        if path == "/jobs":
            with QUEUE_CV:
                q = len(QUEUE)
            return self._json({"jobs": recent(20), "queued": q, "busy": _busy.is_set()})
        m = re.match(r"^/jobs/(p3d_[0-9a-f]{10})$", path)
        if m:
            with JOBS_LOCK:
                j = JOBS.get(m.group(1))
                pj = _public(j) if j else None
            return self._json(pj) if pj else self._json({"ok": False, "error": "unknown job"}, 404)
        if path.startswith("/files/"):
            name = os.path.basename(path[len("/files/"):])
            fm = FILE_RX.match(name)
            if not fm:
                return self.send_error(400)
            fpath = os.path.join(OUT_DIR, name)
            if not os.path.exists(fpath):
                return self.send_error(404, "expired or unknown")
            with open(fpath, "rb") as f:
                data = f.read()
            ext = os.path.splitext(name)[1]
            self.send_response(200)
            self.send_header("Content-Type", _CT.get(ext, "application/octet-stream"))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            if ext == ".stl":
                with JOBS_LOCK:
                    fn = (JOBS.get(fm.group(1)) or {}).get("filename") or name
                self.send_header("Content-Disposition", f'attachment; filename="{fn}"')
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > MAX_UPLOAD:
            return self._json({"ok": False, "error": "picture too big (25 MB max)"}, 413)
        body = self.rfile.read(length) if length > 0 else b""
        if parsed.path == "/config":
            try:
                patch = json.loads(body.decode() or "{}")
            except Exception:
                return self._json({"ok": False, "error": "bad json"}, 400)
            snap = apply_config(patch)
            snap["ok"] = True
            return self._json(snap)
        if parsed.path == "/convert":
            q = urllib.parse.parse_qs(parsed.query)
            g = lambda k: (q.get(k, [""])[0] or "").strip()   # noqa: E731
            if not body:
                return self._json({"ok": False, "error": "no picture"}, 400)
            try:
                h = float(g("height_mm")) if g("height_mm") else None
            except ValueError:
                h = None
            machine = g("machine") or None
            try:
                versions = max(1, min(3, int(g("versions") or 1)))      # versions-v1: same picture, different seeds
            except ValueError:
                versions = 1
            jobs, ahead = [], 0
            try:
                for v in range(versions):
                    seed = 1234 if v == 0 else int.from_bytes(os.urandom(3), "big")
                    job, a = new_job(body, g("mode") or "photo", h, machine=machine, source=g("source") or "web",
                                     name=g("name"), seed=seed, version=(v + 1) if versions > 1 else None)
                    jobs.append(job)
                    ahead = ahead if v else a
            except OverflowError:
                if not jobs:
                    return self._json({"ok": False, "error": "queue is full, try again later"}, 429)
            except ValueError as e:
                return self._json({"ok": False, "error": str(e)}, 400)
            if machine:
                for job in jobs:
                    notify_pc(job, "queued")
            return self._json({"ok": True, "job": _public(jobs[0]), "jobs": [_public(j) for j in jobs],
                               "ahead": ahead})
        m = re.match(r"^/jobs/(p3d_[0-9a-f]{10})/cancel$", parsed.path)
        if m:
            return self._json({"ok": cancel_job(m.group(1))})
        m = re.match(r"^/jobs/(p3d_[0-9a-f]{10})/delete$", parsed.path)
        if m:
            return self._json({"ok": delete_job(m.group(1))})
        if parsed.path == "/jobs/clear":
            return self._json({"ok": True, "deleted": clear_jobs()})
        self.send_error(404)


def serve_http():
    httpd = ThreadingHTTPServer(("0.0.0.0", HTTP_PORT), Handler)
    log.info("3D Print HTTP on :%d (files in %s)", HTTP_PORT, OUT_DIR)
    httpd.serve_forever()


def main():
    load_config()
    load_jobs()
    log.info("JAY 3D Print addon starting (model=%s, threads=%d, nice=%d, stub=%s)",
             CFG["model"], THREADS, NICE, STUB)
    threading.Thread(target=serve_http, daemon=True).start()
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=reaper_loop, daemon=True).start()
    client.on_connect = on_connect
    client.on_message = on_message
    deadline = time.time() + 60
    while True:
        try:
            client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
            break
        except (ConnectionRefusedError, OSError):
            if time.time() >= deadline:
                raise
            time.sleep(1)
    client.loop_forever()


if __name__ == "__main__":
    main()
