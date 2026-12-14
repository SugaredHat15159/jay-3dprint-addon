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

SPACE = os.getenv("PRINT3D_ONLINE_SPACE", "microsoft/TRELLIS.2")


def pick_endpoint(api):
    eps = api.get("named_endpoints") or {}
    for want in ("/generate_glb", "/image_to_3d", "/generate"):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--resolution", default="1024")
    a = ap.parse_args()
    try:
        from gradio_client import Client, handle_file
        client = Client(SPACE, token=os.getenv("HF_TOKEN") or None, verbose=False)
        try:                                           # the demo makes its temp folder on page load
            client.predict(api_name="/start_session")
        except Exception:
            pass
        name, ep = pick_endpoint(client.view_api(print_info=False, return_format="dict"))
        kwargs = {}
        for p in ep.get("parameters", []):
            pn = p.get("parameter_name") or ""
            low = pn.lower()
            if "image" in low:
                kwargs[pn] = handle_file(a.image)
            elif low == "seed":
                kwargs[pn] = a.seed
            elif "randomize" in low:
                kwargs[pn] = False
            elif "resolution" in low:
                kwargs[pn] = a.resolution
            elif "decimation" in low:
                kwargs[pn] = 500000                    # keep as much shape detail as the demo allows
            elif "texture" in low and "size" in low:
                kwargs[pn] = 1024                      # we print, so colour barely matters: smallest = fastest
        result = client.predict(api_name=name, **kwargs)
        src = first_file(result)
        if not src:
            raise RuntimeError(f"the demo returned no file ({str(result)[:120]})")
        shutil.copyfile(src, a.out)
        print(json.dumps({"ok": True, "glb": a.out, "endpoint": name}))
    except Exception as e:
        msg = str(e).strip().splitlines()[0][:300] if str(e).strip() else type(e).__name__
        print(json.dumps({"ok": False, "error": msg}))
        sys.exit(1)


if __name__ == "__main__":
    main()
