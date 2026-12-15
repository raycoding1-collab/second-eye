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


def apply_fine_grain(img_path: str, out_path: str, strength: float = 0.012, seed: int = 20261215):
    """Apply subtle, luminance-weighted monochromatic + slight chroma photographic grain post-denoise."""
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    rng = random.Random(seed)
    px = im.load()
    # Lightweight deterministic pixel pass for small images; for 4K use numpy inside Blender python
    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y]
            lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
            # Real film grain peaks in midtones, rolls off in deep blacks and clipped whites
            weight = 4.0 * lum * (1.0 - lum)
            g_mono = rng.gauss(0.0, 255.0 * strength * (0.25 + 0.75 * weight))
            nr = max(0, min(255, int(round(r + g_mono))))
            ng = max(0, min(255, int(round(g + g_mono))))
            nb = max(0, min(255, int(round(b + g_mono))))
            px[x, y] = (nr, ng, nb)
    save_clean_png(im, out_path)
    return out_path

