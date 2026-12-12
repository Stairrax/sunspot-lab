from pathlib import Path
import pandas as pd, numpy as np
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent
a = (
    pd.read_csv(root / "areas.csv")
    .query("eligible")
    .sort_values(["track", "date"])
    .reset_index(drop=True)
)
imgs = np.load(root / "masks.npz")
for start in range(0, len(a), 80):
    chunk = a.iloc[start : start + 80]
    pic = Image.new("RGB", (960, 116 * ((len(chunk) + 7) // 8)), "white")
    draw = ImageDraw.Draw(pic)
    for i, r in chunk.iterrows():
        x, y = i % 8 * 120, (i - start) // 8 * 116
        cut = imgs[r.key][0]
        gray = Image.fromarray(np.uint8(np.clip((cut - 0.2) * 290, 0, 255)))
        pic.paste(gray, (x + 8, y + 14))
        draw.text((x + 4, y), f"{i}   T{r.track}  {r.date[-2:]}", "black")
    pic.save(root / f"view{start}.png")
a.to_csv(root / "review.csv", index=False)
