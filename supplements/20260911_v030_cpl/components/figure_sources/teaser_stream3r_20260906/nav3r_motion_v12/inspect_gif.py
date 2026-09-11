"""Extract already-delivered GIF frames for palette and layout inspection."""
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parent
with Image.open(root/'deliverables/nav3r_livingroom_motion_v12.gif') as gif:
    for index in [0,276]:
        gif.seek(index)
        gif.convert('RGB').save(root/f'decoded_qa/gif_frame_{index:03d}.png')
