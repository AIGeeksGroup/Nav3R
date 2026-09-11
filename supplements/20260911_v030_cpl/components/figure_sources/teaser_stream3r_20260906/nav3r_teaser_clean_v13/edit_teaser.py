"""Remove only four outer text labels from the original vector PDF content."""
from pathlib import Path
import hashlib, json, subprocess
import numpy as np
from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import ContentStream, RectangleObject

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'nav3r_teaser_v11/deliverables/nav3r_livingroom_teaser.pdf'
OUT=ROOT/'output/pdf'
QA=ROOT/'qa'
NAME='nav3r_livingroom_teaser'
POPPLER=Path('C:/Users/12844/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin')
REMOVE={
    'Nav3R',
    'Streaming RGB-D reconstruction',
    'Shared-scale geometry; bounded cache: first-frame anchor + up to five recent views',
    'Known intrinsics; predicted depth preserved. Uncompressed; no geometric completion.',
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(path,prefix,height):
    subprocess.run([str(POPPLER/'pdftoppm.exe'),'-png','-singlefile','-scale-to-x','1520','-scale-to-y',str(height),str(path),str(prefix)],check=True,capture_output=True)


def xobjects(page):
    return {k:hashlib.sha256(v.get_object().get_data()).hexdigest() for k,v in page['/Resources']['/XObject'].items()}


def text_ops(page,reader):
    return [str(a[0]) for a,op in ContentStream(page.get_contents(),reader).operations if op==b'Tj']


def main():
    OUT.mkdir(parents=True,exist_ok=True);QA.mkdir(exist_ok=True)
    before=sha(SOURCE);reader=PdfReader(SOURCE);assert len(reader.pages)==1
    orig=reader.pages[0];expected=[s for s in text_ops(orig,reader) if s not in REMOVE]
    writer=PdfWriter();writer.clone_document_from_reader(reader)
    page=writer.pages[0];stream=ContentStream(page.get_contents(),writer)
    removed=[];kept=[]
    for operands,op in stream.operations:
        if op==b'Tj' and str(operands[0]) in REMOVE:
            removed.append(str(operands[0]))
        else:kept.append((operands,op))
    assert len(removed)==4 and set(removed)==REMOVE
    stream.operations=kept;page.replace_contents(stream)
    # Proof at the original page size: only the requested text-show operators
    # were removed. Keep this intermediate out of the delivery directory.
    uncropped=QA/'labels_removed_uncropped.pdf'
    with uncropped.open('wb') as f:writer.write(f)
    scale=504/1520
    top_cut_px,bottom_cut_px=48,774
    lower=(840-bottom_cut_px)*scale
    height=(bottom_cut_px-top_cut_px)*scale
    page.add_transformation(Transformation().translate(ty=-lower))
    page.mediabox=RectangleObject([0,0,504,height])
    page.cropbox=RectangleObject([0,0,504,height])
    writer.add_metadata({'/Title':'Nav3R teaser - outer text removed','/Subject':str(reader.metadata.get('/Subject',''))})
    target=OUT/f'{NAME}.pdf'
    with target.open('wb') as f:writer.write(f)
    result=PdfReader(target);new=result.pages[0]
    assert text_ops(new,result)==expected
    assert xobjects(new)==xobjects(orig), 'An image or vector form changed'
    fonts=[]
    for resource in new['/Resources']['/Font'].values():
        font=resource.get_object();desc=font['/FontDescriptor'].get_object()
        assert '/FontFile2' in desc or '/FontFile3' in desc or '/FontFile' in desc
        fonts.append(str(font['/BaseFont']))
    render(SOURCE,QA/'original',840)
    render(uncropped,QA/'labels_removed_uncropped',840)
    render(target,OUT/NAME,726)
    a=np.asarray(Image.open(QA/'original.png').convert('RGB'),dtype=np.int16)
    b=np.asarray(Image.open(QA/'labels_removed_uncropped.png').convert('RGB'),dtype=np.int16)
    # The removed footer's anti-aliasing begins at row 772. Its pixels are
    # deliberately excluded from the protected central-diagram comparison.
    difference=np.abs(a[48:768]-b[48:768])
    assert not difference.any(), 'Central diagram pixels changed'
    assert sha(SOURCE)==before
    log=dict(status='automated_checks_passed_pending_visual_review',source=str(SOURCE),source_sha256=before,
        source_unchanged=True,removed_texts=removed,remaining_text_show_count=len(expected),
        preserved_image_and_form_objects=len(xobjects(new)),image_and_form_hashes_unchanged=True,
        central_diagram_max_pixel_difference=int(difference.max()),embedded_fonts=fonts,
        removed_blank_margins_px=dict(top=48,bottom=66),output_page_points=[504,height],
        vector_text_preserved=True,output=str(target),output_sha256=sha(target))
    (ROOT/'verification.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(log,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
