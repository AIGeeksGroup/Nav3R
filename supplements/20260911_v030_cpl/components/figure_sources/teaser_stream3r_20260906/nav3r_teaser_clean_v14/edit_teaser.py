"""Finish outer-label removal without clipping letters or changing the diagram."""
from pathlib import Path
import sys,json
import numpy as np
from PIL import Image
from pypdf import PdfReader,PdfWriter
from pypdf.generic import ContentStream,RectangleObject

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'nav3r_teaser_clean_v13'))
import edit_teaser as prior
SOURCE=ROOT.parent/'nav3r_teaser_clean_v13/output/pdf/nav3r_livingroom_teaser.pdf'
OUT=ROOT/'output/pdf';QA=ROOT/'qa'
REMOVE={'Selected RGB-D observations','Anchor reuse (schematic)'}


def main():
    OUT.mkdir(parents=True,exist_ok=True);QA.mkdir(exist_ok=True)
    before=prior.sha(SOURCE);r=PdfReader(SOURCE);original=r.pages[0]
    old_text=prior.text_ops(original,r)
    expected=[s for s in old_text if s not in REMOVE]
    w=PdfWriter();w.clone_document_from_reader(r);p=w.pages[0]
    stream=ContentStream(p.get_contents(),w);kept=[];removed=[]
    for operands,op in stream.operations:
        if op==b'Tj' and str(operands[0]) in REMOVE:removed.append(str(operands[0]))
        else:kept.append((operands,op))
    assert len(removed)==2 and set(removed)==REMOVE
    stream.operations=kept;p.replace_contents(stream)
    uncropped=QA/'text_removed_uncropped.pdf'
    with uncropped.open('wb') as f:w.write(f)
    # Remove 30 pixels of newly empty top margin at 1520 px display width.
    # The uppermost arrow remains about 17 px below the new page edge.
    new_height=float(p.mediabox.height)-30*504/1520
    p.mediabox=RectangleObject([0,0,504,new_height])
    p.cropbox=RectangleObject([0,0,504,new_height])
    w.add_metadata({'/Title':'Nav3R teaser - all outer headings removed'})
    target=OUT/'nav3r_livingroom_teaser.pdf'
    with target.open('wb') as f:w.write(f)
    new_r=PdfReader(target);new=new_r.pages[0]
    assert prior.text_ops(new,new_r)==expected
    for forbidden in REMOVE|prior.REMOVE:
        assert forbidden not in new.extract_text()
    assert prior.xobjects(new)==prior.xobjects(original)
    fonts=[]
    for obj in new['/Resources']['/Font'].values():
        font=obj.get_object();desc=font['/FontDescriptor'].get_object()
        assert any(k in desc for k in ['/FontFile','/FontFile2','/FontFile3'])
        fonts.append(str(font['/BaseFont']))
    prior.render(SOURCE,QA/'previous',726)
    prior.render(uncropped,QA/'text_removed_uncropped',726)
    prior.render(target,OUT/'nav3r_livingroom_teaser',696)
    a=np.asarray(Image.open(QA/'previous.png').convert('RGB'),dtype=np.int16)
    b=np.asarray(Image.open(QA/'text_removed_uncropped.png').convert('RGB'),dtype=np.int16)
    diff=np.abs(a[44:]-b[44:])
    assert not diff.any(), 'Diagram below removed labels changed'
    assert prior.sha(SOURCE)==before
    log=dict(status='automated_checks_passed_pending_visual_review',source=str(SOURCE),source_sha256=before,source_unchanged=True,
        additionally_removed=removed,all_six_outer_texts_absent=True,remaining_text_show_count=len(expected),
        preserved_image_and_form_objects=len(prior.xobjects(new)),image_and_form_hashes_unchanged=True,
        protected_diagram_max_pixel_difference=int(diff.max()),embedded_fonts=fonts,
        extra_top_margin_trim_px=30,output_page_points=[504,new_height],output=str(target),output_sha256=prior.sha(target))
    (ROOT/'verification.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(log,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
