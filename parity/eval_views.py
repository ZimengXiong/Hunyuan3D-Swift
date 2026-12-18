"""Dev-only: quantify that extra views change the shape the way the views say.

For each mesh, orthographic silhouettes are rendered at the four yaws and compared (IoU, after
cropping both to their bounding box and fitting into a square) with the input view masks.
Silhouettes of opposite views are mirror images, so front/back (and left/right) can't be told
apart this way: the informative number is the side profile, which a front-only run has to guess.
The yaw/mirror that matches the left view is fixed once from the reference mesh and then used
for every mesh, so the comparison is apples to apples.

Also prints mesh validity and the Chamfer distance between meshes (unit-bbox normalised).

usage: eval_views.py --ref v4_all.glb --left left.png [--front front.png] mesh1.glb mesh2.glb ...
"""
import argparse, json, sys
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from render_mesh_lib import load  # noqa: E402

S = 192


def fit(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((S, S), bool)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    side = max(h, w)
    canvas = np.zeros((side, side), np.uint8)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = m * 255
    return np.array(Image.fromarray(canvas).resize((S, S), Image.BILINEAR)) > 127


def image_mask(path):
    im = Image.open(path).convert("RGBA")
    a = np.array(im)[..., 3]
    if a.min() < 250:
        return fit(a > 127)
    rgb = np.array(im)[..., :3].astype(int)
    bg = np.median(np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), 0)
    return fit(np.abs(rgb - bg).sum(-1) > 40)


def silhouette(V, F, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
    P = (V @ R.T)[:, :2]
    lo, hi = P.min(0), P.max(0)
    n = 512
    xy = (P - lo) / (hi - lo).max() * (n - 1)
    xy[:, 1] = (n - 1) - xy[:, 1]
    im = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(im)
    for t in xy[F]:
        d.polygon([tuple(t[0]), tuple(t[1]), tuple(t[2])], fill=255)
    return fit(np.array(im) > 0)


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def chamfer(A, B, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    def norm(V):
        lo, hi = V.min(0), V.max(0)
        return (V - (lo + hi) / 2) / (hi - lo).max()
    a = norm(A)[rng.choice(len(A), min(n, len(A)), replace=False)]
    b = norm(B)[rng.choice(len(B), min(n, len(B)), replace=False)]
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(d.min(1)).mean() + np.sqrt(d.min(0)).mean()) / 2


def validity(V, F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
    return {"vertices": int(len(V)), "faces": int(len(F)), "boundary_edges": int((cnt == 1).sum()),
            "nonmanifold_edges": int((cnt > 2).sum()), "degenerate_faces": int((area < 1e-12).sum()),
            "nan": bool(np.isnan(V).any())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--left", required=True)
    ap.add_argument("--front")
    ap.add_argument("meshes", nargs="+")
    a = ap.parse_args()

    left = image_mask(a.left)
    front = image_mask(a.front) if a.front else None
    yaws = [0, np.pi / 2, np.pi, -np.pi / 2]

    # fix the side yaw + mirror from the reference (all views given)
    Vr, Fr = load(a.ref)
    best = max(((iou(np.fliplr(silhouette(Vr, Fr, y)) if m else silhouette(Vr, Fr, y), left), y, m)
                for y in (np.pi / 2, -np.pi / 2) for m in (False, True)))
    _, side_yaw, side_mirror = best
    print(json.dumps({"side_yaw_deg": round(float(np.degrees(side_yaw))), "side_mirror": side_mirror,
                      "left_mask_self_asymmetry_iou": round(iou(left, np.fliplr(left)), 4)}))

    meshes = {}
    for path in a.meshes:
        V, F = load(path)
        meshes[path] = V
        sil = silhouette(V, F, side_yaw)
        if side_mirror:
            sil = np.fliplr(sil)
        row = {"mesh": path.rsplit("/", 1)[-1], **validity(V, F),
               "side_iou_vs_left_view": round(iou(sil, left), 4),
               "side_iou_vs_mirrored_left": round(iou(sil, np.fliplr(left)), 4)}
        if front is not None:
            f0 = silhouette(V, F, 0)
            row["front_iou"] = round(max(iou(f0, front), iou(np.fliplr(f0), front)), 4)
        print(json.dumps(row))

    names = list(meshes)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            print(json.dumps({"chamfer": [names[i].rsplit("/", 1)[-1], names[j].rsplit("/", 1)[-1]],
                              "value": round(chamfer(meshes[names[i]], meshes[names[j]]), 5)}))


if __name__ == "__main__":
    main()
