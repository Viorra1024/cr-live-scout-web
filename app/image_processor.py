from __future__ import annotations

import io
from PIL import Image, ImageOps

HEADER_CROP_RATIO = 0.32
MIN_TARGET_WIDTH = 720
MAX_TARGET_WIDTH = 800
JPEG_QUALITY = 72


def crop_and_encode_header(image_bytes: bytes) -> bytes:
    """
    Crops top 32% of an iOS/Android Clash Royale screenshot (below Dynamic Island / status bar),
    compresses width to 720–800px, and saves JPEG at quality 72% for fast Gemini OCR.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        crop_h = max(1, int(h * HEADER_CROP_RATIO))
        cropped = img.crop((0, 0, w, crop_h))

        cw, ch = cropped.size
        if cw > MAX_TARGET_WIDTH:
            new_w = MAX_TARGET_WIDTH
            new_h = max(1, int(ch * (new_w / cw)))
            cropped = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
        elif 0 < cw < MIN_TARGET_WIDTH:
            scale = min(2.0, MIN_TARGET_WIDTH / cw)
            new_w = min(MAX_TARGET_WIDTH, int(cw * scale))
            new_h = max(1, int(ch * (new_w / cw)))
            cropped = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        out = io.BytesIO()
        cropped.save(out, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        return out.getvalue()
