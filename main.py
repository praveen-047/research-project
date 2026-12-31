

import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

# ----------------------------------------------------------------- settings
WORK_SIZE = 1600        # long side of the cropped plate is resized to this
RIM_FRAC = 0.17         # fraction of plate radius treated as rim (raise if rim remains)
MIN_COLONY_AREA = 60    # smallest colony (pixels at WORK_SIZE)
SPLIT_AREA_FACTOR = 1.5  # blob bigger than this x median colony area ...
SPLIT_MIN_ELONG = 1.25   # ... and this elongated is split into two colonies
SPLIT_MIN_DIST = 7      # min distance between colony centres (lower = more splitting)
GLARE_FACTOR = 1.35     # pixel is glare if brighter than agar x this ...
GLARE_MAX_SAT = 70      # ... and nearly colourless
GLARE_HALO_FACTOR = 1.12  # soft halo around glare is also removed
WRITING_STRONG = 30     # stroke core: this much darker than surrounding agar
WRITING_WEAK = 16       # stroke soft edge / shadow
TARGET_AGAR = 150       # agar brightness after normalisation (neutral grey)

BLUR_MIN = 8.0          # Laplacian variance below this = blurry  (calibrate on your images)
EXPOSURE_RANGE = (50, 205)
GLARE_MAX_FRAC = 0.40
CROWD_MAX_FRAC = 0.35
MIN_COLONIES = 3
MIN_VISIBLE_FRAC = 0.35


# --------------------------------------------------- 1. find plate and crop it
def find_plate_circle(img):
    """Fit a circle to the outer plate edge (works even if the plate is cut off)."""

    h, w = img.shape[:2]

    g = cv2.GaussianBlur(
        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
        (0, 0), 5
    )

    t, _ = cv2.threshold(
        g, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    m = (g > t).astype(np.uint8)

    m = cv2.morphologyEx(
        m,
        cv2.MORPH_CLOSE,
        np.ones((25, 25), np.uint8)
    )

    n, lab, st, _ = cv2.connectedComponentsWithStats(m)

    if n < 2:
        return w / 2, h / 2, min(h, w) * 0.5

    m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)

    cnts, _ = cv2.findContours(
        m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    pts = max(cnts, key=len)[:, 0, :].astype(np.float64)

    b = 8

    keep = (
        (pts[:, 0] > b) &
        (pts[:, 0] < w - 1 - b) &
        (pts[:, 1] > b) &
        (pts[:, 1] < h - 1 - b)
    )

    p = pts[keep]

    if len(p) < 100:
        return w / 2, h / 2, min(h, w) * 0.5

    A = np.c_[
        2 * p[:, 0],
        2 * p[:, 1],
        np.ones(len(p))
    ]

    cx, cy, c0 = np.linalg.lstsq(
        A,
        (p ** 2).sum(1),
        rcond=None
    )[0]

    # Correct circle radius calculation
    radius_squared = c0 + cx**2 + cy**2

    if radius_squared <= 0 or not np.isfinite(radius_squared):
        return w / 2, h / 2, min(h, w) * 0.5

    R = float(np.sqrt(radius_squared))

    return cx, cy, R

def crop_plate(img):
    """Crop to the inside of the rim. Returns crop, roi mask, visible-plate fraction."""
    h, w = img.shape[:2]
    cx, cy, R = find_plate_circle(img)
    r = R * (1 - RIM_FRAC)
    x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
    x1, y1 = min(w, int(cx + r)), min(h, int(cy + r))
    crop = img[y0:y1, x0:x1]
    s = WORK_SIZE / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    roi = np.zeros(crop.shape[:2], np.uint8)
    cv2.circle(roi, (int((cx - x0) * s), int((cy - y0) * s)), int(r * s), 255, -1)
    visible = float((roi > 0).sum() / (np.pi * (r * s) ** 2))
    return crop, roi > 0, min(visible, 1.0)


# ------------------------------------------------------------ 2. find colonies
def find_colonies(crop, roi):
    """Blue colonies -> labelled instances (touching colonies split by watershed)."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blue = (H > 90) & (H < 130) & (S > 90) & (V > 35) & roi
    blue = cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    blue = ndi.binary_fill_holes(blue > 0)

    d = cv2.GaussianBlur(ndi.distance_transform_edt(blue).astype(np.float32), (0, 0), 1.2)
    cc, _ = ndi.label(blue)
    peaks = peak_local_max(d, min_distance=SPLIT_MIN_DIST, threshold_abs=2.5, labels=cc)
    markers = np.zeros(blue.shape, np.int32)
    for i, (r, c) in enumerate(peaks, 1):
        markers[r, c] = i
    labels = watershed(-d, markers, mask=blue)

    for p in regionprops(labels):
        if p.area < MIN_COLONY_AREA:
            labels[labels == p.label] = 0

    # second pass: heavily overlapped pairs are too big and elongated for one colony -> split in two
    props = regionprops(labels)
    if props:
        med = np.median([p.area for p in props])
        nxt = labels.max() + 1
        for p in props:
            ratio = p.axis_major_length / max(p.axis_minor_length, 1e-6)
            if p.area > SPLIT_AREA_FACTOR * med and ratio > SPLIT_MIN_ELONG:
                pts = np.column_stack(np.nonzero(labels == p.label)).astype(np.float32)
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
                _, lab2, _ = cv2.kmeans(pts, 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
                sel = pts[lab2.ravel() == 1].astype(int)
                labels[sel[:, 0], sel[:, 1]] = nxt
                nxt += 1

    ids = np.unique(labels[labels > 0])
    out = np.zeros_like(labels)
    for new, old in enumerate(ids, 1):
        out[labels == old] = new
    return out


# ------------------------------------------- 3. find reflections and handwriting
def find_artefacts(crop, roi, colonies):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    col_dil = cv2.dilate((colonies > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    agar_V = np.median(V[roi & ~col_dil])

    # reflections: strong glare seeds, grown into the softer bright halo around them
    strong = ((V > agar_V * GLARE_FACTOR) & (S < GLARE_MAX_SAT) & roi).astype(np.uint8)
    strong = cv2.morphologyEx(strong, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    weak = ((V > agar_V * GLARE_HALO_FACTOR) & (S < GLARE_MAX_SAT + 20) & roi).astype(np.uint8)
    weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab = cv2.connectedComponents(weak)
    glare = np.isin(lab, np.unique(lab[strong > 0])) & (lab > 0)
    glare = _drop_small(glare, 300)
    glare = cv2.morphologyEx(glare, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    glare = cv2.dilate(glare, np.ones((11, 11), np.uint8))

    # handwriting / printed text: dark strokes (black-hat) - strong core, grown into soft edges
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    bh = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, se).astype(np.int16) - gray
    ok = roi & ~col_dil & (S < 110)
    strong = ((bh > WRITING_STRONG) & ok).astype(np.uint8)
    weak = ((bh > WRITING_WEAK) & ok).astype(np.uint8)
    weak = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab = cv2.connectedComponents(weak)
    dark = np.isin(lab, np.unique(lab[strong > 0])) & (lab > 0)
    dark = _drop_small(dark, 200)
    dark = cv2.dilate(dark, np.ones((9, 9), np.uint8))

    keep_out = cv2.dilate((colonies > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    glare = (glare > 0) & roi & ~keep_out
    writing = (dark > 0) & roi & ~keep_out & ~glare
    return glare, writing


def _drop_small(mask, min_area):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    out = np.zeros_like(mask, np.uint8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 1
    return out


# ------------------------------------------------ 4. erase artefacts (fill agar)
def masked_blur(img, valid, sigma):
    v = valid.astype(np.float32)
    num = cv2.GaussianBlur(img * v[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(v, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)[..., None], den


def push_pull_fill(img, valid):
    """Smoothly fill invalid pixels from valid neighbours (multi-scale, no banding)."""
    w = valid.astype(np.float32)
    levels = [(img * w[..., None], w)]
    while min(levels[-1][1].shape) > 8:
        i, wt = levels[-1]
        levels.append((cv2.pyrDown(i), cv2.pyrDown(wt)))
    est = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)[..., None]
    for i, wt in reversed(levels[:-1]):
        up = cv2.pyrUp(est, dstsize=(i.shape[1], i.shape[0]))
        local = i / np.maximum(wt, 1e-6)[..., None]
        a = np.clip(wt * 2.0, 0, 1)[..., None]
        est = a * local + (1 - a) * up
    return est


def erase_artefacts(crop, roi, colonies, artefact):
    """Replace artefact pixels with smooth agar estimated from clean surroundings."""
    img = crop.astype(np.float32)
    col_dil = cv2.dilate((colonies > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    valid = roi & ~artefact & ~col_dil
    # fill the whole plate area from valid agar, then smooth it so no seams or bands remain
    fill = push_pull_fill(img, valid)
    fill = cv2.GaussianBlur(fill, (0, 0), 10)
    a = cv2.GaussianBlur(artefact.astype(np.float32), (0, 0), 3)[..., None]   # feather edges
    a = np.clip(a * 1.5, 0, 1)
    return np.clip(img * (1 - a) + fill * a, 0, 255), valid


# --------------------------------------------- 5. even lighting + colour check
def normalise(clean, valid, roi):
    bg, _ = masked_blur(clean, valid, WORK_SIZE * 0.12)       # smooth agar background
    out = clean / np.maximum(bg, 1.0) * TARGET_AGAR            # flat-field + neutral colour
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[~roi] = 255                                            # rim/background -> white
    return out


# ------------------------------------------------------------- 6. quality
def quality(crop, roi, colonies, glare, writing, visible):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    art = cv2.dilate((glare | writing).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    area = float(roi.sum())
    blur = float(cv2.Laplacian(gray, cv2.CV_64F)[roi & ~art].var())
    exposure = float(gray[roi & ~glare].mean())
    n = int(colonies.max())
    crowd = float((colonies > 0).sum() / area)
    glare_frac = float(glare.sum() / area)
    write_frac = float(writing.sum() / area)

    reasons = []
    if blur < BLUR_MIN:
        reasons.append("image blurry")
    if not EXPOSURE_RANGE[0] <= exposure <= EXPOSURE_RANGE[1]:
        reasons.append("bad exposure")
    if glare_frac > GLARE_MAX_FRAC:
        reasons.append("heavy glare")
    if n < MIN_COLONIES:
        reasons.append("very few colonies")
    if crowd > CROWD_MAX_FRAC:
        reasons.append("crowded plate")
    if visible < MIN_VISIBLE_FRAC:
        reasons.append("plate mostly outside frame")

    crowd_label = "low" if crowd < 0.05 else ("medium" if crowd < 0.20 else "high")
    return dict(count=n, crowd=crowd, crowd_label=crowd_label, blur=blur, exposure=exposure,
                glare=glare_frac, writing=write_frac, visible=visible,
                flag="MANUAL_REVIEW" if reasons else "OK", reasons=reasons)


# ----------------------------------------------------- 7. draw the one image
def draw_text(img, text, org, scale, color, thick=1, outline=False):
    if outline:
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def annotate(norm, roi, colonies, artefact):
    out = norm.copy()
    # red = removed artefacts and rim boundary
    for m in (artefact.astype(np.uint8), roi.astype(np.uint8)):
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, (0, 0, 255), 2, cv2.LINE_AA)
    # green = colonies with IDs
    for p in regionprops(colonies):
        m = (colonies == p.label).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, (0, 220, 0), 1, cv2.LINE_AA)
        cy, cx = p.centroid
        draw_text(out, str(p.label), (int(cx) + 10, int(cy) - 10), 0.5, (255, 255, 255), 1, outline=True)
    return out


def stats_box(width, name, q):
    """Separate text box drawn above the image."""
    pad, line_h, fs = 18, 36, 0.78
    lines = [
        (f"Plate analysis: {name}", (30, 30, 30), 2),
        (f"Colonies: {q['count']}     Crowding: {q['crowd']*100:.1f}% ({q['crowd_label']})     "
         f"Plate visible: {q['visible']*100:.0f}%", (30, 30, 30), 1),
        (f"Blur score: {q['blur']:.1f}     Exposure: {q['exposure']:.0f}/255     "
         f"Glare removed: {q['glare']*100:.0f}%     Writing removed: {q['writing']*100:.1f}%", (30, 30, 30), 1),
    ]
    flag_txt = "FLAG: OK" if q["flag"] == "OK" else "FLAG: MANUAL_REVIEW - " + ", ".join(q["reasons"])
    flag_col = (0, 140, 0) if q["flag"] == "OK" else (0, 90, 220)
    lines.append((flag_txt, flag_col, 2))
    lines.append(("Green = colony outline + ID     Red = removed reflection / writing / rim", (90, 90, 90), 1))

    # shrink font if a line is wider than the box
    inner = width - 2 * pad - 20
    for txt, _, th in lines:
        while cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0] > inner and fs > 0.3:
            fs -= 0.02
    h = pad * 2 + line_h * len(lines)
    box = np.full((h + 20, width, 3), 255, np.uint8)
    cv2.rectangle(box, (10, 10), (width - 10, h + 10), (245, 245, 245), -1)
    cv2.rectangle(box, (10, 10), (width - 10, h + 10), (60, 60, 60), 2)
    y = 10 + pad + 24
    for txt, col, th in lines:
        draw_text(box, txt, (10 + pad, y), fs, col, th)
        y += line_h
    return box


# ------------------------------------------------------------------- main
def main(path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read image: {path}")
    name = os.path.basename(path)

    crop, roi, visible = crop_plate(img)                    # 1 crop, rim/background removed
    colonies = find_colonies(crop, roi)                     # 2 colonies (split)
    glare, writing = find_artefacts(crop, roi, colonies)    # 3 reflections + writing
    artefact = glare | writing
    clean, valid = erase_artefacts(crop, roi, colonies, artefact)   # 4 erase them
    norm = normalise(clean, valid, roi)                     # 5 even light, neutral colour
    q = quality(crop, roi, colonies, glare, writing, visible)       # 6 quality flag

    result = annotate(norm, roi, colonies, artefact)        # 7 single image
    final = np.vstack([stats_box(result.shape[1], name, q), result])

    os.makedirs("output", exist_ok=True)
    out_path = os.path.join("output", os.path.splitext(name)[0] + "_result.png")
    cv2.imwrite(out_path, final)
    print(f"Colonies: {q['count']} | crowding {q['crowd']*100:.1f}% ({q['crowd_label']}) | "
          f"blur {q['blur']:.1f} | exposure {q['exposure']:.0f} | flag {q['flag']} {q['reasons']}")
    print("Saved:", out_path)




if __name__ == "__main__":
    image_path = "/Users/praveen/PycharmProjects/gramPositive/data/yolo_plate_dataset/images/train/E-(10).jpeg"

    main(image_path)