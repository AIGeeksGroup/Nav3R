"""Inspect every generated card and expose contact sheets without labels or scores."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;P=H/'object_choice_review_r2';O=P/'visual_audit'
def main():
    assert not O.exists();O.mkdir();secret=json.loads((P/'private_mapping.json').read_text());pub=json.loads((P/'reviewer_1.json').read_text())['cards']
    assert len(secret)==len(pub)==108 and all(x['label'] is None for x in pub)
    assert json.loads((P/'reviewer_2.json').read_text())['cards']==pub
    sizes=[];hashes={}
    for r in pub:
        f=P/'cards'/f"{r['card_id']}.jpg"
        with Image.open(f) as im:im.verify()
        with Image.open(f) as im:sizes.append(im.size)
        hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    assert set(sizes)=={(1300,900)}
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    for k in range(6):
        sheet=Image.new('RGB',(1300,1908),'white');d=ImageDraw.Draw(sheet)
        for j,r in enumerate(pub[k*18:(k+1)*18]):
            with Image.open(P/'cards'/f"{r['card_id']}.jpg") as im:im.thumbnail((430,270));sheet.paste(im,((j%3)*433,(j//3)*318))
            d.text(((j%3)*433+8,(j//3)*318+282),r['card_id'],fill='black',font=font)
        sheet.save(O/f'contact_{k+1:02d}.jpg',quality=90)
    (O/'delivery_audit.json').write_text(json.dumps(dict(passed=True,cards=108,images_decodable=True,image_sizes=[list(x) for x in sorted(set(sizes))],reviewer_answers_all_empty=True,image_sha256=hashes),indent=2))
    print('108 images checked; 6 contact sheets created; no human scores generated.')
if __name__=='__main__':main()
