"""Mesh clean-up and preview rendering for the JAY 3D Print addon.

Pure numpy + trimesh, no GPU and no OpenGL, so it runs anywhere and can be
tested without the AI model.

  prepare_for_print(mesh, height_mm) -> (mesh, info)
      Takes the raw AI mesh (Y-up, arbitrary scale) and returns a slicer-ready
      mesh: floaters removed, normals fixed, holes filled where possible,
      Z-up, flat base sitting on Z=0, centred on X/Y, scaled to height_mm,
      decimated to a sane face count.

  render_preview(mesh, size) -> PIL.Image
      A shaded 3/4 view of the mesh (software point-splat z-buffer).

Author: SugaredHat15159
"""
import math

import numpy as np
import trimesh

UP_Y_TO_Z = trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0])


def to_single_mesh(obj):
    """Scene / list / Trimesh -> one Trimesh."""
    if isinstance(obj, trimesh.Scene):
        geoms = [g for g in obj.dump() if isinstance(g, trimesh.Trimesh)] if hasattr(obj, "dump") \
            else list(obj.geometry.values())
        obj = trimesh.util.concatenate(geoms) if geoms else trimesh.Trimesh()
    elif isinstance(obj, (list, tuple)):
        obj = trimesh.util.concatenate([to_single_mesh(o) for o in obj])
    if not isinstance(obj, trimesh.Trimesh):
        # hy3dgen "Latent2MeshOutput" style objects
        v = getattr(obj, "mesh_v", None)
        f = getattr(obj, "mesh_f", None)
        if v is None or f is None:
            raise TypeError(f"not a mesh: {type(obj).__name__}")
        obj = trimesh.Trimesh(vertices=np.asarray(v), faces=np.asarray(f), process=False)
    return obj


def _basic_clean(m):
    m = m.copy()
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    return m


def remove_floaters(m, keep_frac=0.005):
    """Drop disconnected bits smaller than keep_frac (0.5%) of the biggest piece."""
    parts = m.split(only_watertight=False)
    if len(parts) <= 1:
        return m, 0
    sizes = np.array([len(p.faces) for p in parts])
    keep = [p for p, n in zip(parts, sizes) if n >= keep_frac * sizes.max()]
    return trimesh.util.concatenate(keep), len(parts) - len(keep)


def decimate(m, max_faces, agg=7):
    if not max_faces or len(m.faces) <= max_faces:
        return m
    try:
        import fast_simplification
        v, f = fast_simplification.simplify(
            np.asarray(m.vertices, dtype=np.float32), np.asarray(m.faces, dtype=np.int64),
            target_reduction=1.0 - float(max_faces) / len(m.faces), agg=agg)
        out = trimesh.Trimesh(vertices=v, faces=f, process=True)
        if len(out.faces):
            return out
    except Exception:
        pass
    try:
        return m.simplify_quadric_decimation(face_count=int(max_faces))
    except Exception:
        return m


def decimate_watertight(m, max_faces):
    """Decimate, but never hand back a mesh with holes: try gentler settings, then a
    bigger face budget, and finally keep the full mesh (decimate-guard-v1)."""
    if not max_faces or len(m.faces) <= max_faces:
        return m
    for budget in (max_faces, int(max_faces * 1.5), max_faces * 2):
        for agg in (7, 3):
            d, _ = remove_floaters(decimate(m, budget, agg=agg), keep_frac=0.002)   # drop 2-triangle slivers
            if d.is_watertight and len(d.split(only_watertight=False)) == 1:
                return d
    return m


def flatten_base(m, cut_frac=0.015):
    """Slice a sliver off the bottom and cap it so the model sits flat on the bed."""
    if cut_frac <= 0:
        return m, False
    z0, z1 = m.bounds[0][2], m.bounds[1][2]
    z_cut = z0 + (z1 - z0) * cut_frac
    try:
        cut = m.slice_plane(plane_origin=[0, 0, z_cut], plane_normal=[0, 0, 1], cap=True)
        if cut is not None and len(cut.faces) > 0.5 * len(m.faces):
            return cut, True
    except Exception:
        pass
    return m, False


SMOOTH_ITERS = {0: 0, 1: 6, 2: 15, 3: 30}     # smooth-v1: Taubin passes (keeps volume, unlike plain Laplacian)


def prepare_for_print(mesh, height_mm=100.0, max_faces=200_000, base_cut=0.015, y_up=True,
                      solid=False, solid_res=320, smooth=0):
    """Raw AI mesh -> slicer-ready mesh. Returns (mesh, info dict)."""
    m = _basic_clean(to_single_mesh(mesh))
    if len(m.faces) == 0:
        raise ValueError("empty mesh")
    m, dropped = remove_floaters(m)
    if y_up:
        m.apply_transform(UP_Y_TO_Z)
    m = decimate(m, max_faces)
    m = _basic_clean(m)
    trimesh.repair.fix_normals(m)
    h = float(m.extents[2]) or 1.0
    m.apply_scale(float(height_mm) / h)                 # work in mm from here on
    if SMOOTH_ITERS.get(int(smooth or 0)):                # calm AI noise: bumpy skin, fuzz, ragged edges
        try:
            trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=SMOOTH_ITERS[int(smooth)])
        except Exception:
            pass
    if solid:
        m = solidify(m, solid_res, max_faces=max_faces)
    elif not m.is_watertight:
        trimesh.repair.fill_holes(m)
    m, flat = flatten_base(m, base_cut)
    trimesh.repair.fix_normals(m)
    if flat and m.extents[2] > 0:                      # the base cut took a sliver: back to exact height
        m.apply_scale(float(height_mm) / float(m.extents[2]))

    lo, hi = m.bounds
    m.apply_translation([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])

    ext = m.extents
    info = {
        "faces": int(len(m.faces)),
        "watertight": bool(m.is_watertight),
        "pieces": int(len(m.split(only_watertight=False))),
        "floaters_removed": int(dropped),
        "flat_base": bool(flat),
        "solid": bool(solid),
        "smooth": int(smooth or 0),
        "size_mm": [round(float(x), 1) for x in ext],      # X (width), Y (depth), Z (height)
    }
    if m.is_watertight:
        vol = abs(float(m.volume))
        info["volume_cm3"] = round(vol / 1000.0, 1)
    return m, info


def render_preview(mesh, size=512, color=(255, 122, 26), bg=(20, 17, 15), yaw_deg=-30, pitch_deg=18,
                   samples=None, seed=0):
    """Shaded 3/4 view of a Z-up mesh, front facing -Y. Returns a PIL RGB image."""
    from PIL import Image
    m = to_single_mesh(mesh)
    ss = 2                                            # supersample, then downscale
    W = size * ss
    n = int(samples or W * W * 2.2)
    rng = np.random.default_rng(seed)
    pts, fidx = trimesh.sample.sample_surface(m, n, seed=rng) if _sample_takes_seed() \
        else trimesh.sample.sample_surface(m, n)
    nrm = _smooth_normals(m, pts, fidx)

    # camera: look from the front (-Y) and a bit above, turned 3/4
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
    R = rx @ rz
    c = (m.bounds[0] + m.bounds[1]) / 2.0
    p = (pts - c) @ R.T
    nr = nrm @ R.T
    # view space: x right, z up, y = depth (away from camera)
    span = max(np.ptp(p[:, 0]), np.ptp(p[:, 2])) or 1.0
    scale = (W * 0.86) / span
    px = np.clip((p[:, 0] * scale + W / 2).astype(np.int64), 0, W - 1)
    py = np.clip((W / 2 - p[:, 2] * scale).astype(np.int64), 0, W - 1)
    depth = p[:, 1]

    light = np.array([-0.35, -0.75, 0.55]); light /= np.linalg.norm(light)
    lam = np.abs(nr @ light)                          # two-sided, survives flipped faces
    rim = np.clip(1.0 - np.abs(nr[:, 1]), 0, 1) ** 3 * 0.25
    shade = np.clip(0.22 + 0.78 * lam + rim, 0, 1.15)

    pix = py * W + px
    order = np.lexsort((depth, pix))                 # by pixel, then nearest first
    pix_s = pix[order]
    first = np.ones(len(pix_s), dtype=bool)
    first[1:] = pix_s[1:] != pix_s[:-1]
    win = order[first]

    try:
        import cv2
    except Exception:
        cv2 = None
    # a pixel no front sample landed on can be "won" by the far side of the model:
    # drop winners much deeper than their neighbours and let hole-filling cover them
    if cv2 is not None:
        zbuf = np.full(W * W, np.inf, dtype=np.float32)
        zbuf[pix[win]] = depth[win]
        zmin = cv2.erode(zbuf.reshape(W, W), np.ones((5, 5), np.uint8)).reshape(-1)
        tol = span * 0.025
        win = win[depth[win] <= zmin[pix[win]] + tol]

    img = np.empty((W * W, 3), dtype=np.float32)
    img[:] = bg
    col = np.asarray(color, dtype=np.float32)
    img[pix[win]] = np.clip(col[None, :] * shade[win, None], 0, 255)
    img = img.reshape(W, W, 3).astype(np.uint8)

    # close pin-holes: empty pixels surrounded by model take the neighbour colour
    try:
        hit = np.zeros(W * W, dtype=np.uint8); hit[pix[win]] = 255
        hit = hit.reshape(W, W)
        closed = cv2.morphologyEx(hit, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for _ in range(2):
            holes = (closed > 0) & (hit == 0)
            if not holes.any():
                break
            dil = cv2.dilate(img, np.ones((3, 3), np.uint8))
            img[holes] = dil[holes]
            hit[holes] = 255
    except Exception:
        pass
    return Image.fromarray(img, "RGB").resize((size, size), Image.LANCZOS)


def _smooth_normals(m, pts, fidx):
    """Vertex normals interpolated across each face (smooth shading); face normals as fallback."""
    try:
        tri = m.triangles[fidx]
        bary = trimesh.triangles.points_to_barycentric(tri, pts)
        vn = m.vertex_normals[m.faces[fidx]]                  # (n, 3, 3)
        nrm = np.einsum("nk,nkj->nj", bary, vn)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        ok = ln[:, 0] > 1e-8
        nrm[ok] /= ln[ok]
        nrm[~ok] = m.face_normals[fidx][~ok]
        return nrm
    except Exception:
        return m.face_normals[fidx]


def _sample_takes_seed():
    import inspect
    try:
        return "seed" in inspect.signature(trimesh.sample.sample_surface).parameters
    except (TypeError, ValueError):
        return False


def demo_figure():
    """A small Y-up test figure (body, head, arms, plus a floater) for tests / stub mode."""
    parts = []
    body = trimesh.creation.capsule(height=0.8, radius=0.25, count=[48, 48])
    body.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    parts.append(body)
    head = trimesh.creation.icosphere(subdivisions=3, radius=0.22); head.apply_translation([0, 0.75, 0])
    parts.append(head)
    for sx in (-1, 1):
        arm = trimesh.creation.cylinder(radius=0.07, height=0.6, sections=16)
        arm.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
        arm.apply_translation([0.33 * sx, 0.1, 0])
        parts.append(arm)
    speck = trimesh.creation.icosphere(subdivisions=0, radius=0.02); speck.apply_translation([0.6, 0.9, 0.3])
    parts.append(speck)
    return trimesh.util.concatenate(parts)


def solidify(m, resolution=320, max_faces=250_000, snap=0.6):
    """Rebuild the surface as one closed, printable shell (make-solid-v1).

    1. voxelise at max_extent/resolution and fill the inside -> always watertight;
       gaps smaller than a voxel are sealed, paper-thin parts (glasses, hair strands)
       come out at least about a voxel thick
    2. marching cubes on a lightly blurred volume, decimate to max_faces
    3. snap each vertex back toward the original surface (at most snap*voxel), so
       the voxel terracing disappears and the original detail comes back
    Units stay as they came in (mm when called after scaling).
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage import measure
    m = to_single_mesh(m)
    pitch = float(max(m.extents)) / float(resolution)
    vox = m.voxelized(pitch)
    grid = np.pad(vox.matrix, 2)                       # padding keeps the outside connected
    shell = ndimage.binary_closing(grid, iterations=1) | grid
    solid = ndimage.binary_fill_holes(shell)
    # Busts and cropped figures come out of the AI open at the bottom, so a 3D fill
    # sees no inside. Filling each horizontal (Z) slice in 2D closes those: every
    # level of an open-bottomed torso is still a closed ring. (solid-fill-v2)
    for k in range(shell.shape[2]):
        sl = shell[:, :, k]
        if sl.any():
            solid[:, :, k] |= ndimage.binary_fill_holes(sl)
    field = ndimage.gaussian_filter(solid.astype(np.float32), sigma=0.9)
    verts, faces, _, _ = measure.marching_cubes(field, level=0.5)
    verts = verts * pitch + (vox.transform[:3, 3] - 2 * pitch)
    out = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    out, _ = remove_floaters(out, keep_frac=0.002)
    out = decimate_watertight(out, max_faces)
    if snap > 0:
        pts, _ = trimesh.sample.sample_surface(m, max(500_000, min(2_500_000, len(m.faces) * 10)))
        _, idx = cKDTree(pts).query(out.vertices, workers=-1)
        d = pts[idx] - out.vertices
        n = np.linalg.norm(d, axis=1, keepdims=True)
        out.vertices = out.vertices + d * np.minimum(1.0, (snap * pitch) / np.maximum(n, 1e-9))
    try:
        trimesh.smoothing.filter_taubin(out, lamb=0.5, nu=-0.53, iterations=2)
    except Exception:
        pass
    trimesh.repair.fix_normals(out)
    return out
