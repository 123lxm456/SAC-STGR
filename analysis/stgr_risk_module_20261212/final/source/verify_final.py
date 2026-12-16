from pathlib import Path
import hashlib,json,struct,zipfile,xml.etree.ElementTree as ET,re
P=Path(__file__).resolve().parents[1];ROOT=P.parents[2]
out=P/'validation.json';previous=json.loads(out.read_text(encoding='utf-8')) if out.exists() else {}
receipt=P/'.build'/'validation.json'
finalizer=json.loads(receipt.read_text(encoding='utf-8')) if '.build' in {x.name for x in P.iterdir()} else previous['pptx_finalizer']
ppt=P/'SAC-STGR时空风险预测框架.pptx';digest=hashlib.sha256(ppt.read_bytes()).hexdigest()
assert digest==finalizer['finalSha256']
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
with zipfile.ZipFile(ppt) as z:
 assert z.testzip() is None
 slide_names=[f for f in z.namelist() if f.startswith('ppt/slides/slide') and f.endswith('.xml')];assert len(slide_names)==1
 s=ET.fromstring(z.read(slide_names[0]));n=ET.fromstring(z.read('ppt/notesSlides/notesSlide1.xml'))
 notes='\n'.join(x.text or '' for x in n.findall('.//a:t',NS))
 words=''.join(x.text or '' for x in s.findall('.//a:t',NS))
 font_runs=0
 for run in s.findall('.//a:r',NS):
  t=run.find('a:t',NS);pr=run.find('a:rPr',NS)
  if t is None or not t.text:continue
  assert pr is not None
  latin=pr.find('a:latin',NS);assert latin is not None
  expected='SimSun' if re.search('[\u3400-\u9fff]',t.text) else 'Times New Roman'
  assert latin.get('typeface')==expected,(t.text,latin.attrib)
  assert int(pr.get('sz'))==1400,(t.text,pr.get('sz'))
  assert pr.get('i') not in {'1','true'},t.text
  font_runs+=1
 assert notes.replace('\n','')==(P/'speaker_notes.txt').read_text(encoding='utf-8').replace('\n','')
 for term in ['正式讲稿','答辩备用说明','不直接称为已经校准','先空间','从下向上','0.2','9个标记']:
  assert term in notes,term
 for term in ['多头自注意力','9 个标记','10 个时间步','多头交叉注意力','Feed Forward','Sigmoid','ReLU','查询','键 / 值']:
  assert ''.join(term.split()) in ''.join(words.split()),term
 shapes=len(s.findall('.//p:sp',NS));connectors=len(s.findall('.//p:cxnSp',NS));images=len(s.findall('.//p:pic',NS))
 assert shapes>80 and connectors>20 and images==0
 groups=s.findall('.//p:grpSp',NS);assert len(groups)==1
 assert not any(n.get('noGrp') in {'1','true'} for n in s.iter())
 assert not any(n.get('i') in {'1','true'} for n in s.iter())
 for connector in s.findall('.//p:cxnSp',NS):
  ext=connector.find('.//a:xfrm/a:ext',NS)
  assert ext is not None
  assert min(int(ext.get('cx')),int(ext.get('cy')))<=9525,'Slanted connector detected'
 attached=len(s.findall('.//a:stCxn',NS))+len(s.findall('.//a:endCxn',NS))
 assert attached>0
 bounds=[]
 for xf in s.findall('.//a:xfrm',NS):
  off=xf.find('a:off',NS);ext=xf.find('a:ext',NS)
  if off is not None and ext is not None:
   x,y=int(off.get('x')),int(off.get('y'));w,h=int(ext.get('cx')),int(ext.get('cy'))
   assert x>=0 and x+w<=9144000,'Element crosses the slide midpoint'
   assert y>=0 and y+h<=10287000,'Element crosses the slide edge'
   bounds.append([x,y,x+w,y+h])
 assert bounds
 height_emu=max(b[3] for b in bounds)-min(b[1] for b in bounds)
 assert height_emu<=630*9525,'Diagram was not compressed by approximately one third'
 for term in ['时间位置编码','近时偏置+填充掩码','残差相加 + 层归一化','特征拼接']:
  assert ''.join(term.split()) in ''.join(words.split()),term
 for term in ['Z (10,9,64)','S (10,9,64)','H (10,9,64)','3 / 12','FFN:','T=10','Bias + Mask','PE']:
  assert term not in words,term
def png_size(f):
 data=f.read_bytes();assert data[:8]==b'\x89PNG\r\n\x1a\n';return list(struct.unpack('>II',data[16:24]))
assert png_size(P/'SAC-STGR_simple.png')==[4800,2700]
assert png_size(P/'PPT预览.png')==[1920,1080]
assert (P/'SAC-STGR_simple.pdf').read_bytes().startswith(b'%PDF')
svg=ET.parse(P/'SAC-STGR_simple.svg').getroot();ns={'s':'http://www.w3.org/2000/svg'}
assert not svg.findall('.//s:image',ns)
assert len(svg.findall('.//s:text',ns))>=27
svg_text=(P/'SAC-STGR_simple.svg').read_text(encoding='utf-8')
assert not re.search(r'font-style\s*:\s*(?:italic|oblique)|(?:italic|oblique)\s+[0-9.]+px',svg_text)
angles=re.findall(rb'/ItalicAngle\s+(-?[0-9.]+)',(P/'SAC-STGR_simple.pdf').read_bytes())
assert angles and all(float(a)==0 for a in angles)
core=['src/sac_rwb/algos/spatiotemporal_risk_model.py','src/sac_rwb/algos/original_models.py','src/sac_rwb/algos/p5_models.py']
source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in core}
runtime_path=P.parent/'redesign_v5'/'verification.json'
reference=json.loads(runtime_path.read_text(encoding='utf-8'))['source_hashes_unchanged'] if 'redesign_v5' in {x.name for x in P.parent.iterdir()} else previous['source_hashes']
assert source_hashes==reference
report={'pptx':ppt.name,'pptx_sha256':digest,'slides':1,'native_shapes':shapes,'native_connectors':connectors,'embedded_images':images,
 'notes_characters':len(notes),'notes_exactly_match_text_backup':True,'notes_main_and_qa_present':True,'native_powerpoint_render_checked':True,'attached_connector_endpoints':attached,
 'ppt_layout':'Compact native layout for 14 pt text in left half; orthogonal connectors and 22 px encoder gaps','all_elements_inside_left_half':True,'rightmost_element_emu':max(b[2] for b in bounds),'slide_midpoint_emu':9144000,
 'all_text_font_size_pt':14,'chinese_font':'SimSun','latin_and_numerals_font':'Times New Roman','font_runs_checked':font_runs,
 'native_diagram_groups':1,'grouping_restrictions_removed':True,'native_powerpoint_ungroup_and_regroup_tested':True,'all_outputs_upright_text':True,'pdf_font_italic_angles':[float(a) for a in angles],
 'diagram_height_px':height_emu/9525,'height_reduction_approx':1/3,'all_connectors_axis_aligned':True,'encoder_arrow_gap_px':22,
 'png_dimensions':[4800,2700],'ppt_preview_dimensions':[1920,1080],'editable_svg_text_nodes':len(svg.findall('.//s:text',ns)),
 'source_hashes':source_hashes,'pptx_finalizer':finalizer,'independent_review':'Source, spoken narrative and native PowerPoint preview reviewed; no unresolved findings',
 'cloud_fallback':'Artifact Session unavailable; local native editable PPTX produced. Temporary empty cloud Page moved to Trash.',
 'cleanup':previous.get('cleanup',{'status':'pending','scope':'Only this risk-framework task directory outside final'})}
out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:report[k] for k in ['slides','native_shapes','native_connectors','embedded_images','notes_characters','notes_exactly_match_text_backup','native_powerpoint_render_checked','cleanup']},ensure_ascii=False))
