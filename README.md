# JAY 3D Print Addon

**Author: SugaredHat15159** · A [JAY](https://github.com/SugaredHat15159/Jay) addon.

Turn a picture or a sketch into a printable **STL**, entirely on your own server,
on the CPU. Copy a picture, say *"hey Jay, turn my clipboard into an STL"*, and a
few minutes later the STL is on your PC, ready for the slicer.

It uses [Hunyuan3D-2mini Turbo](https://huggingface.co/tencent/Hunyuan3D-2mini)
for the shape (no texture, since a slicer doesn't need colour), then cleans the
mesh up for printing.

---

## What it does

1. **Takes a picture.** It can come from your PC clipboard (voice, tray menu or
   Ctrl+Alt+3), the dashboard's **3D Print** page, or HTTP.
2. **Sketch mode (optional).** Line art is shaded into a "real" picture first by the
   [imagegen addon](https://github.com/SugaredHat15159/jay-imagegen-addon)'s
   ControlNet-lineart. Image-to-3D models need shading to judge depth, so raw line
   art comes out flat. If imagegen isn't installed it uses the raw sketch.
3. **Cuts out the background** with rembg. This is skipped if the picture already has
   transparency.
4. **Builds the shape** with Hunyuan3D-2mini Turbo on the CPU.
5. **Makes it printable.** With **Make solid** on (the default), the mesh is rebuilt as one
   closed piece: gaps are sealed, and paper-thin parts like glasses or hair strands come out at
   least ~0.3 mm thick. That adds about 30 s. It also removes floating bits, fixes normals, fills holes where
   it can, stands the model upright (Z up), cuts a flat base, centres it and scales it
   to your height.
6. **Delivers it.** STL + GLB + a preview picture. The PC that asked downloads the STL
   to `Downloads\JAY 3D` and shows a card with the preview.

Jobs run one at a time at low CPU priority (`nice 15`), so the wake word and
speech-to-text stay responsive while a model is building. The model (~5 GB RAM) is
loaded on the first job and freed after 30 idle minutes.

**Good for:** figurines, statues, toys, decorations, characters.
**Not for:** parts that must fit (brackets, mounts). The shape is a guess, with no
real dimensions, and the back of the object is invented. Model those in CAD.

---

## Voice

| Say | Does |
|---|---|
| "turn my clipboard into an STL" | clipboard picture → STL |
| "make a 3D model from my sketch, 15 centimetres tall" | sketch mode, 150 mm tall |
| "3D print my clipboard" | same as the first |
| "how's my 3D model" / "is my STL done" | progress |
| "cancel the 3D model" | stops it |
| "send me the last STL" / "… to the desktop" | re-sends the last one |

Said **on a PC**, the PC app handles it directly and uploads its own clipboard.
Said **to the room**, JAY asks the PC you used last (or the one you name: "…on the
desktop") for its clipboard.

Words that switch on sketch mode: *sketch, drawing, drew, doodle, line art*.
Heights: *mm / millimetres, cm / centimetres, inches*. The default is 100 mm.

> The folder is named `3dprint` on purpose: JAY checks addon patterns in folder
> order, and `3dprint` sorts before `imagegen`, whose "sketch …" pattern would
> otherwise grab "turn my sketch into an STL".

---

## Install

From the JAY root on the server:

```bash
./addon.sh add https://github.com/SugaredHat15159/jay-3dprint-addon
cd addons/3dprint && cp .env.example .env    # edit if your tailnet IP isn't 100.119.255.57
cd /srv/jay && ./addon.sh rebuild
```

The first build is big, because of CPU torch. The **first job** downloads the model
weights (~3 GB) and the background-removal model (~170 MB) into the
`3dprint_models` volume, so it takes longer than later jobs.

Check the plumbing without the AI model by setting `PRINT3D_STUB=1` in `.env`.
Jobs then return a dummy figure in a second.

---

## How long it takes

This is a rough guess for an i7-1185G7 (8 threads). It hasn't been measured yet.

- Photo: about 3–8 minutes
- Sketch mode: add a few minutes for the shading step

The dashboard page has **Model**:
- *Fast*: Hunyuan3D-2mini Turbo (0.6B), 5 steps.
- *Better*: Hunyuan3D-2 Turbo (1.1B), 5 steps, about twice as slow, ~5 GB extra download the first time.
- *Max quality*: Hunyuan3D-2 without the turbo shortcut. It uses 30 real steps, the finest mesh
  detail (512), its own full-quality decoder, a finer solid rebuild and 20 shading steps for
  sketches. That's roughly 30-60 min a model on Jay's CPU, and another ~5 GB download first time.

- *Best: online*: sends the cut-out picture to a free demo on Hugging Face, brings the shape back
  in about 1-3 minutes, then does smoothing, Make solid and delivery locally. It tries Microsoft's
  TRELLIS.2 first. Free accounts can't use that one, because it books 360 s of GPU time and that
  needs PRO. In practice it uses Tencent's Hunyuan3D-2.1 demo, a newer and bigger model than the
  local one. This is the one part that isn't local: **the picture leaves the house**. Free GPU time
  is limited per day; put a free Hugging Face token in `HF_TOKEN` for more. If both demos refuse,
  the job falls back to *Better* on the CPU, and the job's notes say which model was used.

The local ones run on the CPU at low priority. Switching takes effect on the next job.

**Versions:** ask for 2 or 3 versions of the same picture. Each uses a different random seed, and
the results can differ a lot, so pick the best one.

**Smoothing** (off / light / medium / strong): calms AI noise (bumpy skin, fuzz, ragged
edges) before Make solid. It won't add detail, but prints come out cleaner.

It also has **Detail** (octree 256 is fast, 384 is finer but slower) and
**Steps** (5 is right for the Turbo model).

---

## How it plugs into JAY

- **Subscribes:** `skill/3dprint/request` (voice), `skill/3dprint/job` (pictures from
  the PC app), `skill/3dprint/config/set`, `pc/status/+` (to know which PC you used
  last)
- **Publishes:** `tts/request`, `skill/3dprint/state` (retained, for dashboards),
  `pc/command/<pc>` (`print3d_clipboard` asks a PC for its clipboard;
  `print3d_result` tells it the STL is ready)
- **HTTP** on `:8139`: `GET /config`, `POST /config`,
  `POST /convert?mode=&height_mm=&machine=` (raw image body), `GET /jobs`,
  `GET /jobs/<id>`, `POST /jobs/<id>/cancel`, `GET /files/<id>.stl|.glb|_preview.png`

Finished files are kept for 14 days (`PRINT3D_KEEP_DAYS`).

---

## Licences

The addon code: JAY Personal-Use License (see [LICENSE](LICENSE)).

The Hunyuan3D-2 model and code are Tencent's, under the **Tencent Hunyuan
Non-Commercial License**. They're fine for personal use. They aren't licensed for
commercial use, or for use in the EU, the UK or South Korea. Read Tencent's licence
before using it for anything else.
