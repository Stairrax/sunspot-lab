import base64
import csv
import io
import json
import random
import sys
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent
data = root/'data/full'
keys = list(csv.DictReader((data/'review.csv').read_text(encoding='utf-8-sig').splitlines()))
random.Random(12122026).shuffle(keys)
images = {}
with np.load(sys.argv[1] if len(sys.argv)>1 else data/'masks.npz') as masks:
    for row in keys:
        key = row['key']
        buffer = io.BytesIO()
        pixels = np.uint8(np.clip((masks[key][0]-.2)*290,0,255))
        Image.fromarray(pixels).save(buffer,format='PNG')
        images[key] = base64.b64encode(buffer.getvalue()).decode()
assert len(images)==154
html = (root/'blind_template.html').read_text(encoding='utf8')
(root/'Sunspots_blind.html').write_text(html.replace('JSON.parse("{}")',json.dumps(images)),encoding='utf8')
