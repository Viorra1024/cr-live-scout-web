from __future__ import annotations

import io
from PIL import Image, ImageOps

HEADER_CROP_RATIO = 0.32
MIN_TARGET_WIDTH = 1080
MAX_TARGET_WIDTH = 1440
JPEG_QUALITY = 85


def crop_and_encode_header(image_bytes: bytes) -> bytes:
    """
    Crops top 32% of an iOS/Android Clash Royale screenshot (below Dynamic Island / status bar),
    normalizes width to >=1080px so Pass Royale gradient nicknames remain sharp, and saves JPEG 85%.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        crop_h = max(1, int(h * HEADER_CROP_RATIO))
        cropped = img.crop((0, 0, w, crop_h))

        cw, ch = cropped.size
        if cw > MAX_TARGET_WIDTH:
            new_w = MIN_TARGET_WIDTH
            new_h = max(1, int(ch * (new_w / cw)))
            cropped = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
        elif 0 < cw < MIN_TARGET_WIDTH:
            scale = min(2.0, MIN_TARGET_WIDTH / cw)
            cropped = cropped.resize((int(cw * scale), max(1, int(ch * scale))), Image.Resampling.LANCZOS)

        out = io.BytesIO()
        cropped.save(out, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        return out.getvalue()
