"""Wrap the Artifact Tool-authored native objects in one editable DrawingML group."""
import sys,zipfile,io,xml.etree.ElementTree as ET
from pathlib import Path
p=Path(sys.argv[1]);P='http://schemas.openxmlformats.org/presentationml/2006/main';A='http://schemas.openxmlformats.org/drawingml/2006/main'
ET.register_namespace('p',P);ET.register_namespace('a',A)
ns={'p':P,'a':A}
with zipfile.ZipFile(p) as z:
 entries=[(i,z.read(i.filename)) for i in z.infolist()]
root=ET.fromstring(dict((i.filename,d) for i,d in entries)['ppt/slides/slide1.xml'])
unlocked=0
for node in root.iter():
 if node.get('noGrp') in {'1','true'}:
  node.attrib.pop('noGrp');unlocked+=1
tree=root.find('.//p:spTree',ns)
members=[c for c in tree if c.tag in {f'{{{P}}}sp',f'{{{P}}}cxnSp',f'{{{P}}}pic',f'{{{P}}}graphicFrame'}]
assert members
bounds=[]
for c in members:
 xf=c.find('.//a:xfrm',ns);off=xf.find('a:off',ns);ext=xf.find('a:ext',ns)
 x,y=int(off.get('x')),int(off.get('y'));w,h=int(ext.get('cx')),int(ext.get('cy'));bounds.append((x,y,x+w,y+h))
left=min(b[0] for b in bounds);top=min(b[1] for b in bounds);width=max(b[2] for b in bounds)-left;height=max(b[3] for b in bounds)-top
gid=max(int(n.get('id')) for n in root.findall('.//p:cNvPr',ns))+1
group=ET.Element(f'{{{P}}}grpSp');nv=ET.SubElement(group,f'{{{P}}}nvGrpSpPr')
ET.SubElement(nv,f'{{{P}}}cNvPr',{'id':str(gid),'name':'SAC-STGR风险预测框架（可取消组合）'})
ET.SubElement(nv,f'{{{P}}}cNvGrpSpPr');ET.SubElement(nv,f'{{{P}}}nvPr')
props=ET.SubElement(group,f'{{{P}}}grpSpPr');xf=ET.SubElement(props,f'{{{A}}}xfrm')
for tag,attrs in [('off',{'x':left,'y':top}),('ext',{'cx':width,'cy':height}),('chOff',{'x':left,'y':top}),('chExt',{'cx':width,'cy':height})]:
 ET.SubElement(xf,f'{{{A}}}{tag}',{k:str(v) for k,v in attrs.items()})
for c in members:tree.remove(c);group.append(c)
tree.append(group)
data=ET.tostring(root,encoding='utf-8',xml_declaration=True)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as out:
 for info,raw in entries:out.writestr(info,data if info.filename=='ppt/slides/slide1.xml' else raw)
p.write_bytes(buf.getvalue())
print(f'Unlocked {unlocked} grouping restrictions; grouped {len(members)} native objects without flattening')
