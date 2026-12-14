"""Send one cut-out picture to Microsoft's free TRELLIS.2 demo on Hugging Face and save the GLB.

Runs in its own venv (/opt/hf) because the current gradio_client needs a newer
huggingface_hub than the local 3D model's libraries allow. Called by run_3dprint.py:

    /opt/hf/bin/python trellis_online.py IMAGE.png OUT.glb --seed 1234 [--resolution 1024]

Prints one JSON line: {"ok": true, "glb": "..."} or {"ok": false, "error": "..."}.
HF_TOKEN (optional, free account) raises the daily free-GPU allowance.

Author: SugaredHat15159
"""
import argparse
import json
import os
import shutil
import sys

# online-chain-v1: tried in order. Free accounts can't book GPU slots longer than about 2 min, so
# TRELLIS.2 (asks for 360 s) only works with Hugging Face PRO; Hunyuan3D-2.1 asks for 60 s.
SPACES = [s.strip() for s in os.getenv(
    "PRINT3D_ONLINE_SPACES", "microsoft/TRELLIS.2,tencent/Hunyuan3D-2.1").split(",") if s.strip()]
SPACE = SPACES[0]


def pick_endpoint(api):
    eps = api.get("named_endpoints") or {}
    for want in ("/generate_glb", "/shape_generation", "/image_to_3d", "/generate"):
        if want in eps:
            return want, eps[want]
    for name, ep in eps.items():                       # anything that takes an image and a seed
        names = " ".join((p.get("parameter_name") or "") for p in ep.get("parameters", []))
        if "image" in names and "seed" in names:
            return name, ep
    raise RuntimeError(f"no 3D endpoint on {SPACE} (found: {', '.join(eps) or 'none'})")


def first_file(result):
    """gradio returns a path, a dict with 'path'/'value', or a tuple of those."""
    if isinstance(result, (list, tuple)):
        for r in result:
            f = first_file(r)
            if f:
                return f
        return None
    if isinstance(result, dict):
        for k in ("path", "value", "name"):
            v = result.get(k)
            if isinstance(v, str) and os.path.exists(v):
                return v
            if isinstance(v, (dict, list, tuple)):
                f = first_file(v)
                if f:
                    return f
        return None
    if isinstance(result, str) and os.path.exists(result):
        return result
    return None


def build_kwargs(ep, a):
    kwargs = {}
    for p in ep.get("parameters", []):
        pn = p.get("parameter_name") or ""
        low = pn.lower()
        if low.startswith("mv_image") or low == "caption":
            kwargs[pn] = None                          # Hunyuan: optional extra views / text
        elif "image" in low:
            kwargs[pn] = handle_file(a.image)
        elif low == "seed":
            kwargs[pn] = a.seed
        elif "randomize" in low:
            kwargs[pn] = False
        elif "rembg" in low:
            kwargs[pn] = False                         # we already send a clean cut-out
        elif "resolution" in low and "octree" not in low:
            kwargs[pn] = a.resolution
        elif "octree" in low:
            kwargs[pn] = a.octree                      # mesh detail; 256 = demo default
        elif low == "steps":
            kwargs[pn] = 30
        elif "guidance" in low and not p.get("parameter_has_default"):
            kwargs[pn] = 5.0
        elif "num_chunks" in low:
            kwargs[pn] = 8000
        elif "decimation" in low:
            kwargs[pn] = 500000                        # keep as much shape detail as the demo allows
        elif "texture" in low and "size" in low:
            kwargs[pn] = 1024                          # we print, so colour barely matters: smallest = fastest
    return kwargs


def try_space(space, a):
    """One demo. If a higher detail level runs past the free GPU slot, retry at the demo default."""
    try:
        return _try_space(space, a)
    except Exception as e:
        if a.octree > 256 and "image" not in str(e).lower():
            first = short(e)
            a2 = argparse.Namespace(**vars(a)); a2.octree = 256
            src, name = _try_space(space, a2)
            return src, name + f" (detail {a.octree} failed: {first[:80]}; used 256)"
        raise


def _try_space(space, a):
    client = Client(space, token=os.getenv("HF_TOKEN") or None, verbose=False)
    try:                                               # some demos make their temp folder on page load
        client.predict(api_name="/start_session")
    except Exception:
        pass
    name, ep = pick_endpoint(client.view_api(print_info=False, return_format="dict"))
    result = client.predict(api_name=name, **build_kwargs(ep, a))
    src = first_file(result)
    if not src:
        raise RuntimeError(f"the demo returned no file ({str(result)[:120]})")
    return src, name


def short(e):
    return (str(e).strip().splitlines() or [type(e).__name__])[0][:200]


def main():
    global Client, handle_file
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--resolution", default="1024")
    ap.add_argument("--octree", type=int, default=256)
    a = ap.parse_args()
    errors = []
    try:
        from gradio_client import Client, handle_file
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"gradio_client missing: {short(e)}"}))
        sys.exit(1)
    for space in SPACES:
        try:
            src, name = try_space(space, a)
            shutil.copyfile(src, a.out)
            print(json.dumps({"ok": True, "glb": a.out, "space": space, "endpoint": name,
                              "skipped": errors}))
            return
        except Exception as e:
            errors.append(f"{space.split('/')[-1]}: {short(e)}")
    print(json.dumps({"ok": False, "error": " | ".join(errors) or "no online demo configured"}))
    sys.exit(1)


if __name__ == "__main__":
    main()
