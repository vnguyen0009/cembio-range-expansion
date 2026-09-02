"""Tiled instance-segmentation inference for wormYOLO on large gut-colonization images.

Images are far larger than the model's training tile size (928 px), so we run
inference on overlapping tiles and merge worm masks that get split across tile
boundaries back into single instances.
"""

import colorsys

import numpy as np
import cv2


def normalize_percentile(gray, low_pct=1, high_pct=99):
    """Rescale a grayscale image to 8-bit using a percentile-clipped range, not the true min/max.

    `cv2.normalize(..., cv2.NORM_MINMAX, ...)` anchors its 0-255 scale to the single darkest and
    single brightest pixel in the image -- a single dead/hot sensor pixel, a saturated bright
    speck, or (in this project's images) the shadowed rim of a microfluidic device's circular
    wells is enough to set that anchor. That compresses all the real biological content (worms,
    background) into a narrow slice of the 0-255 output, making the image look far lower-contrast
    than it actually is. Clipping to the `low_pct`/`high_pct` percentiles first (default 1st/99th)
    makes the rescale robust to that handful of extreme-outlier pixels, at the cost of clipping
    genuinely rare bright/dark real signal that happens to fall in that tail.
    """
    lo, hi = np.percentile(gray, [low_pct, high_pct])
    if hi <= lo:
        return np.zeros(gray.shape, dtype=np.uint8)
    # float32 (not float64) and in-place ops keep peak extra memory to ~1x the image size instead of
    # ~4x -- this project's raw composite images are large enough (up to ~270M px) that a naive
    # float64-with-intermediate-copies implementation can exhaust memory outright.
    out = gray.astype(np.float32)
    np.clip(out, lo, hi, out=out)
    out -= lo
    out *= (255.0 / (hi - lo))
    return out.astype(np.uint8)


def compute_tile_origins(dim, tile_size, overlap):
    """Top-left origins (along one axis) for overlapping tiles covering `dim`.

    Always includes an origin flush with the far edge so the last tile isn't
    short, which can otherwise leave a sliver of the image uncovered.
    """
    if dim <= tile_size:
        return [0]

    stride = tile_size - overlap
    origins = list(range(0, dim - tile_size, stride))
    origins.append(dim - tile_size)
    return sorted(set(origins))


def detect_tiled(model, img, tile_size=928, overlap=300, conf=0.25, device='cuda', edge_tol=2, imgsz=None):
    """Run YOLO-seg instance segmentation over an image in overlapping tiles.

    `model.predict()` does *not* infer at the resolution of the tile you hand it -- it always
    resizes to the model's own `imgsz` (loaded from the checkpoint's saved train_args, which can be
    completely different from `tile_size`; e.g. the BBC010 checkpoint defaults to 256 regardless of
    what size tile it's given). Pass `imgsz` explicitly to make the network actually see the tile at
    (approximately) its cropped resolution instead of silently shrinking it further.

    Returns a flat list of instances, each a dict with:
        tile_id          : which tile the instance came from (fragments of the
                            same worm in different tiles will share an
                            overlapping bbox but different tile_id)
        bbox             : (x0, y0, x1, y1) in full-image pixel coordinates
        mask             : boolean mask cropped to bbox
        score            : detection confidence
        touches_tile_edge: whether the mask reaches within `edge_tol` px of its
                           originating tile's border, i.e. whether the tile
                           crop may have truncated the object
    """
    h, w = img.shape[:2]
    y_origins = compute_tile_origins(h, tile_size, overlap)
    x_origins = compute_tile_origins(w, tile_size, overlap)

    predict_kwargs = {'conf': conf, 'device': device, 'retina_masks': True, 'verbose': False}
    if imgsz is not None:
        predict_kwargs['imgsz'] = imgsz

    instances = []
    tile_id = 0
    for y0 in y_origins:
        for x0 in x_origins:
            tile = img[y0:y0 + tile_size, x0:x0 + tile_size]
            th, tw = tile.shape[:2]
            results = model.predict(tile, **predict_kwargs)[0]

            if results.masks is not None:
                masks = results.masks.data.cpu().numpy().astype(bool)
                boxes = results.boxes.xyxy.cpu().numpy()
                scores = results.boxes.conf.cpu().numpy()

                for mask, box, score in zip(masks, boxes, scores):
                    bx0, by0 = int(np.floor(box[0])), int(np.floor(box[1]))
                    bx1, by1 = int(np.ceil(box[2])), int(np.ceil(box[3]))
                    touches_tile_edge = (
                        bx0 <= edge_tol or by0 <= edge_tol
                        or bx1 >= tw - edge_tol or by1 >= th - edge_tol
                    )
                    instances.append({
                        'tile_id': tile_id,
                        'bbox': (x0 + bx0, y0 + by0, x0 + bx1, y0 + by1),
                        'mask': mask[by0:by1, bx0:bx1],
                        'score': float(score),
                        'touches_tile_edge': touches_tile_edge,
                    })

            tile_id += 1

    return instances


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[ri] = rj


def _mask_overlap_fraction(inst_a, inst_b):
    """Fraction of the smaller mask's area (restricted to the shared bbox
    region) that overlaps with the other mask.

    We use containment rather than IoU because two fragments of the same worm
    only share the overlap strip between tiles -- their full masks won't be
    similar in extent, but within the shared region they should coincide.
    """
    ax0, ay0, ax1, ay1 = inst_a['bbox']
    bx0, by0, bx1, by1 = inst_b['bbox']

    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix0 >= ix1 or iy0 >= iy1:
        return 0.0

    a_sub = inst_a['mask'][iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0]
    b_sub = inst_b['mask'][iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]

    inter = np.logical_and(a_sub, b_sub).sum()
    if inter == 0:
        return 0.0

    denom = min(a_sub.sum(), b_sub.sum())
    return inter / denom if denom > 0 else 0.0


def merge_tiled_instances(instances, overlap_frac_thresh=0.3):
    """Merge worm fragments detected in different (overlapping) tiles.

    Fragments are grouped with union-find so a worm crossing 3+ tiles is
    reassembled in one pass, not just pairwise. Each group's masks are OR'd
    together into a single mask over the group's combined bounding box.

    Mask overlap alone can't tell "the same worm continuing across a tile
    seam" apart from "two different worms that happen to touch or cross" --
    at a touching point, two distinct worms' masks genuinely do overlap. So we
    additionally require both instances to touch their own tile's edge: a
    worm fully contained within one tile is already a complete detection and
    should never be merged into another one, even if their masks overlap.
    """
    n = len(instances)
    uf = _UnionFind(n)

    for i in range(n):
        for j in range(i + 1, n):
            if instances[i]['tile_id'] == instances[j]['tile_id']:
                continue  # per-tile NMS already deduped these

            if not (instances[i]['touches_tile_edge'] and instances[j]['touches_tile_edge']):
                continue  # at least one is a complete, non-truncated detection

            ax0, ay0, ax1, ay1 = instances[i]['bbox']
            bx0, by0, bx1, by1 = instances[j]['bbox']
            if ax0 >= bx1 or bx0 >= ax1 or ay0 >= by1 or by0 >= ay1:
                continue  # bboxes don't even overlap

            if _mask_overlap_fraction(instances[i], instances[j]) >= overlap_frac_thresh:
                uf.union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)

    merged = []
    for members in groups.values():
        insts = [instances[m] for m in members]
        x0 = min(inst['bbox'][0] for inst in insts)
        y0 = min(inst['bbox'][1] for inst in insts)
        x1 = max(inst['bbox'][2] for inst in insts)
        y1 = max(inst['bbox'][3] for inst in insts)

        canvas = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for inst in insts:
            ix0, iy0, ix1, iy1 = inst['bbox']
            canvas[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] |= inst['mask']

        merged.append({
            'bbox': (x0, y0, x1, y1),
            'mask': canvas,
            'score': max(inst['score'] for inst in insts),
            'n_fragments': len(insts),
            'fragments': insts,  # per-tile masks that were OR'd together, kept for QC visualization
        })

    return merged


def segment_large_image(model, img, tile_size=928, overlap=300, conf=0.25, device='cuda',
                         overlap_frac_thresh=0.3, imgsz=None):
    """Detect + merge worm instances across a full large image in one call."""
    raw_instances = detect_tiled(model, img, tile_size=tile_size, overlap=overlap,
                                  conf=conf, device=device, imgsz=imgsz)
    return merge_tiled_instances(raw_instances, overlap_frac_thresh=overlap_frac_thresh)


def _instance_color(i):
    """BGR color for instance index `i`.

    Hues are spaced by the golden angle so consecutive indices land far apart on the color
    wheel, keeping colors visually distinct across an arbitrary, unknown-in-advance instance
    count (unlike cycling a short fixed palette, which repeats and reintroduces ambiguity).
    """
    hue = (i * 0.6180339887) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return (int(b * 255), int(g * 255), int(r * 255))


def _mask_contours(bbox, mask):
    x0, y0, _, _ = bbox
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        c[:, 0, 0] += x0
        c[:, 0, 1] += y0
    return contours


def draw_instances(img, instances, thickness=1, alpha=0.45, outline_color=(20, 20, 20),
                    highlight=None, highlight_color=(0, 0, 255)):
    """Draw instance masks on a copy of `img` for QC.

    Fill color is what distinguishes one worm from another (see `_instance_color`); outlines
    are drawn in a single neutral `outline_color` and, for merged instances, drawn per-fragment
    (from each instance's stored `fragments`, one per tile it was detected in) rather than
    around the merged silhouette -- so the tile-seam boundaries inside a reassembled worm stay
    visible instead of being smoothed away into one outline.

    `highlight`, if given, must be one of the dicts in `instances` (matched by identity) and is
    drawn on top in `highlight_color` (fill and outline) so it stands out from the rest.
    """
    base = img.copy()
    overlay = base.copy()

    fill_contours = [(inst, _mask_contours(inst['bbox'], inst['mask'])) for inst in instances]
    fragment_contours = [
        (inst, [_mask_contours(frag['bbox'], frag['mask']) for frag in inst.get('fragments', [inst])])
        for inst in instances
    ]

    for i, (inst, contours) in enumerate(fill_contours):
        if inst is not highlight:
            cv2.drawContours(overlay, contours, -1, _instance_color(i), -1)
    if highlight is not None:
        for inst, contours in fill_contours:
            if inst is highlight:
                cv2.drawContours(overlay, contours, -1, highlight_color, -1)
                break

    vis = cv2.addWeighted(overlay, alpha, base, 1 - alpha, 0)

    for inst, frag_contour_sets in fragment_contours:
        color = highlight_color if inst is highlight else outline_color
        w = thickness + 1 if inst is highlight else thickness
        for contours in frag_contour_sets:
            cv2.drawContours(vis, contours, -1, color, w)

    return vis


def draw_tile_grid(img, x_origins, y_origins, tile_size, offset=(0, 0), color=(0, 255, 255), thickness=3):
    """Draw each tile's boundary rectangle on a copy of `img`, for QC.

    Tiles overlap, so two adjacent tiles' edges show up as a pair of parallel lines `overlap`
    pixels apart -- that gap between lines *is* the overlap band, visible without any extra
    shading. `offset` is the (x, y) full-image coordinate of `img`'s own top-left corner (e.g. a
    QC crop's origin), subtracted from each tile edge so the grid lines land in `img`'s local
    coordinates; OpenCV clips rectangles that fall outside the image, so tiles only partially in
    view are handled for free.

    `thickness` defaults higher than a typical outline because QC crops get displayed in a
    fixed-size matplotlib figure -- a large crop (e.g. one spanning a bad, far-flung merge) gets
    downsampled a lot on render, and a 1px line is exactly the kind of thin feature that
    anti-aliased downsampling smooths away to invisibility while thicker filled regions survive.
    """
    vis = img.copy()
    ox, oy = offset
    for x0 in x_origins:
        for y0 in y_origins:
            top_left = (x0 - ox, y0 - oy)
            bottom_right = (x0 - ox + tile_size, y0 - oy + tile_size)
            cv2.rectangle(vis, top_left, bottom_right, color, thickness)
    return vis
