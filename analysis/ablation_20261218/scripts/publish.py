"""Build lightweight previews, a local reading copy and a SHA-256 inventory."""
import json,re,hashlib,markdown
from pathlib import Path
from PIL import Image
O=Path(__file__).resolve().parents[1]
artifacts=[]
for area,expected in [('figures/training',12),('figures/test',7),('tables',3)]:
    pngs=sorted((O/area).glob('*.png'))
    assert len(pngs)==expected
    for p in pngs:
        pdf=p.with_suffix('.pdf').read_bytes()
        fonts=sorted(set(re.findall(rb'/BaseFont\s*/([^\s/]+)',pdf)))
        assert fonts and all(b'TimesNewRoman' in v for v in fonts),fonts
        assert b'/FontFile2' in pdf and b'/Subtype /Image' not in pdf
        with Image.open(p) as img:
            assert all(abs(dpi-600)<.1 for dpi in img.info['dpi'])
            artifacts.append(dict(path=p.relative_to(O).as_posix(),size=img.size,dpi=img.info['dpi'],pdf_fonts=[x.decode() for x in fonts]))
            if p.stem in ['training_overview','test_overview','main_results']:
                img.thumbnail((1800,1850))
                img.save(O/({'training_overview':'train','test_overview':'test','main_results':'table'}[p.stem]+'_preview.png'))
            else:img.verify()
(O/'data/graphics.json').write_text(json.dumps(artifacts,indent=2))
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>SAC-STGR 消融分析</title>
<style>
body{font:16px/1.85 "Times New Roman","Microsoft YaHei",serif;color:#172c3c;margin:4% auto;padding:0 5%;max-width:1030px}
h1{font-size:2em;border-top:5px solid #0077bb;padding-top:20px}h2{font-size:1.45em;margin-top:2em;border-bottom:1px solid #bbcbda}
h3,strong{color:#004f7a}a{color:#00669b}img{width:100%}table{border-collapse:collapse;border-block:2px solid #172c3c;font-size:95%;width:100%;margin:1.4em 0}thead{border-bottom:1px solid #172c3c}
th,td{padding:.42em;text-align:left}tr,figure{break-inside:avoid}h2,h3{break-after:avoid}
code{overflow-wrap:anywhere}section{overflow:auto}summary{cursor:pointer;color:#00669b}
@media print{body{font-size:10pt;margin:0;padding:0}img{max-height:85vh;object-fit:contain}section{overflow:visible}}
</style><body>"""
for nm in ('analysis','audit'):
    text=(O/(nm+'.md')).read_text(encoding='utf-8')
    html+='<section id="'+nm+'">'+markdown.markdown(text,extensions=['tables']).replace('href="audit.md"','href="#audit"')+'</section>'
html+='<h2>单项图表</h2>'
for row in artifacts:
    p=row['path']
    html+='<details><summary>'+p[:-4]+'</summary><a href="'+p[:-4]+'.pdf">Vector PDF</a> · <a href="'+p+'">600 DPI PNG</a><img loading="lazy" src="'+p+'"></details>'
(O/'report.html').write_text(html+'</body></html>',encoding='utf-8')
files=[p for p in sorted(O.rglob('*')) if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts]
(O/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(O).as_posix()+'\n' for p in files),encoding='utf-8')
print(len(files),'files;',len(artifacts),'verified PNG/PDF pairs')
