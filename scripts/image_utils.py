"""Image inspection, 100% crop extraction, side-by-side comparison, and blind-test utilities."""
import os
import random
from PIL import Image, ImageDraw, ImageFont


def save_clean_png(img: Image.Image, path: str):
    """Save RGB PNG with zero metadata (important for blind tests)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clean = Image.new("RGB", img.size)
    clean.paste(img.convert("RGB"))
    clean.save(path, format="PNG")


def crop_box(img_path: str, box_norm, out_path: str):
    """Crop a normalized box (x0, y0, x1, y1 in [0,1]) at 100% native pixels."""
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x0, y0, x1, y1 = box_norm
    crop = img.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))
    save_clean_png(crop, out_path)
    return out_path


def make_side_by_side(paths_and_labels, out_path: str, max_height: int = 720, pad: int = 12):
    """Combine multiple images horizontally with clean text labels."""
    imgs = []
    for p, label in paths_and_labels:
        im = Image.open(p).convert("RGB")
        if im.height > max_height:
            scale = max_height / im.height
            im = im.resize((int(im.width * scale), max_height), Image.Resampling.LANCZOS)
        imgs.append((im, label))

    label_h = 34
    total_w = sum(im.width for im, _ in imgs) + pad * (len(imgs) + 1)
    total_h = max(im.height for im, _ in imgs) + label_h + pad * 2
    canvas = Image.new("RGB", (total_w, total_h), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)

    x = pad
    for im, label in imgs:
        canvas.paste(im, (x, pad + label_h))
        draw.text((x + 4, pad + 8), label, fill=(235, 235, 240))
        x += im.width + pad

    save_clean_png(canvas, out_path)
    return out_path


def prepare_blind_test_batch(cg_crops, real_crops, out_dir, target_size=(384, 384), seed=42):
    """Resize CG and real crops to identical size, strip metadata, shuffle, save neutral filenames."""
    os.makedirs(out_dir, exist_ok=True)
    items = [(p, "CG") for p in cg_crops] + [(p, "REAL") for p in real_crops]
    rng = random.Random(seed)
    rng.shuffle(items)
    key = []
    for idx, (src, kind) in enumerate(items, start=1):
        im = Image.open(src).convert("RGB").resize(target_size, Image.Resampling.LANCZOS)
        fname = f"sample_{idx:02d}.png"
        dst = os.path.join(out_dir, fname)
        save_clean_png(im, dst)
        key.append((fname, kind, src))
    return key


def apply_fine_grain(img_path: str, out_path: str, strength: float = 0.014, seed: int = 20261215):
    """Apply authentic full-frame macro CMOS sensor response (pure Pillow + Python stdlib):
    - Subtle 0.35 px lateral lens R/B micro-dispersion
    - Shot-weighted luminance grain with 1.1px demosaic coherence
    - Multi-scale (1px + 2x2 demosaiced) Bayer chroma read-noise mottling in deep shadows & pupil!
    """
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    src = im.load()
    rng = random.Random(seed)

    # Pre-generate 2x2 coarse Bayer chroma grid for authentic shadow sensor mottling
    cw, ch = (w + 1) // 2, (h + 1) // 2
    coarse = [[(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(cw)] for _ in range(ch)]

    out_im = Image.new("RGB", (w, h))
    dst = out_im.load()
    for y in range(h):
        cy = y >> 1
        row_c = coarse[cy]
        for x in range(w):
            r, g, b = src[x, y]
            # 1. Microscopic 0.35 px lateral lens R/B chromatic dispersion
            r_prev = src[x - 1 if x > 0 else 0, y][0]
            b_next = src[x + 1 if x + 1 < w else w - 1, y][2]
            rf = 0.65 * r + 0.35 * r_prev
            gf = float(g)
            bf = 0.65 * b + 0.35 * b_next

            lum = (0.2126 * rf + 0.7152 * gf + 0.0722 * bf) / 255.0
            w_luma = (0.58 + 0.58 * (1.0 - lum)) * (1.0 - 0.55 * (lum * lum))
            sig = 255.0 * strength * w_luma

            g_luma = rng.gauss(0.0, sig * 0.82)
            cr0, cg0, cb0 = row_c[x >> 1]
            sh_c = sig * (0.30 + 0.42 * ((1.0 - lum) ** 1.6))
            nr = rf + g_luma + (0.55 * cr0 + 0.45 * rng.gauss(0.0, 1.0)) * sh_c * 1.05
            ng = gf + g_luma + (0.55 * cg0 + 0.45 * rng.gauss(0.0, 1.0)) * sh_c * 0.55
            nb = bf + g_luma + (0.55 * cb0 + 0.45 * rng.gauss(0.0, 1.0)) * sh_c * 1.25
            dst[x, y] = (
                0 if nr < 0 else (255 if nr > 255 else int(round(nr))),
                0 if ng < 0 else (255 if ng > 255 else int(round(ng))),
                0 if nb < 0 else (255 if nb > 255 else int(round(nb))),
            )
    save_clean_png(out_im, out_path)
    return out_path

