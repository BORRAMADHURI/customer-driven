"""
Generates a simple PNG logo for the dashboard using Pillow.
Run once: python assets/create_logo.py
"""

import os

try:
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np

    W, H = 400, 120
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Gradient background pill
    for x in range(W):
        t = x / W
        r = int(108 + (59 - 108) * t)
        g = int(99 + (130 - 99) * t)
        b = int(255 + (246 - 255) * t)
        draw.line([(x, 10), (x, H - 10)], fill=(r, g, b, 230))

    # Rounded corners mask
    mask = Image.new("L", (W, H), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle([0, 0, W, H], radius=20, fill=255)
    img.putalpha(mask)

    # Text
    try:
        font_large = ImageFont.truetype("arial.ttf", 36)
        font_small = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font_large = ImageFont.load_default()
        font_small = font_large

    draw.text((20, 20), "🧠", font=font_large, fill=(255, 255, 255, 255))
    draw.text((75, 22), "AI Customer Analytics", font=font_large, fill=(255, 255, 255, 255))
    draw.text((76, 72), "Powered by Machine Learning & Streamlit", font=font_small, fill=(200, 200, 255, 200))

    out = os.path.join(os.path.dirname(__file__), "logo.png")
    img.save(out)
    print(f"Logo saved to {out}")

except ImportError:
    print("Pillow not installed – skipping logo generation.")
except Exception as e:
    print(f"Logo generation failed: {e}")
