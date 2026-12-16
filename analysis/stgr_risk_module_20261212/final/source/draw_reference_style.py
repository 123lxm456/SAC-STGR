from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches,font_manager
P=Path(__file__).resolve().parents[1]
font_manager.fontManager.addfont('C:/Windows/Fonts/simsun.ttc')
font_manager.fontManager.addfont('C:/Windows/Fonts/times.ttf')
font_manager.fontManager.addfont('C:/Windows/Fonts/timesbd.ttf')
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.style':'normal','mathtext.fontset':'custom','mathtext.default':'rm','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman','mathtext.bf':'Times New Roman:bold','svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False})
W,H=1920,1080
fig=plt.figure(figsize=(19.2,10.8),dpi=100,facecolor='white');ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,W);ax.set_ylim(H,0);ax.axis('off')
# Exact opaque pixel colors from the supplied reference images.
C={'mha':'#9DC3E6','norm':'#FFF2CC','ffn':'#FFD966','embed':'#E5B9B5','concat':'#FFC000','ego':'#B4C6E7','flow':'#C5DFB4','pos':'#C8E5B3','ink':'#000000','border':'#BFBFBF'}
texts=[];labels=[];edges=[];fills=set()
SHIFT=0
def tx(x,y,s,size=26,bold=False,ha='center'):
 x+=SHIFT
 a=ax.text(x,y,s,fontsize=size*.72,ha=ha,va='center',color='black',fontweight='bold' if bold else 'normal',linespacing=1.3,zorder=20);a.set_gid(f'text-{len(texts):03}');texts.append(a);return a
def eq(x,y,s,size=31):return tx(x,y,'$'+s+'$',size)
def rect(x,y,w,h,c='white',stroke='border',r=10,lw=1,dash=False,z=3):
 x+=SHIFT
 fc=C.get(c,c);fills.add(fc)
 a=patches.FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fc,edgecolor=C.get(stroke,stroke),linewidth=lw,linestyle=(0,(4,4)) if dash else '-',zorder=z);ax.add_patch(a);return a
def lab(x,y,w,h,s,c,size=27,bold=False):
 rect(x,y,w,h,c);a=tx(x+w/2,y+h/2,s,size,bold);labels.append((a,x,y,w,h));return a
def ar(pts,lw=1.4,arrow=True):
 pts=[(x+SHIFT,y) for x,y in pts]
 xx,yy=zip(*pts);ax.plot(xx,yy,color='black',lw=lw,zorder=7,solid_capstyle='round')
 if arrow:
  e=np.array(pts[-1],float);d=e-np.array(pts[-2],float);tail=e-d*min(1,13/max(.01,np.linalg.norm(d)))
  ax.add_patch(patches.FancyArrowPatch(tail,e,arrowstyle='-|>',mutation_scale=14,color='black',lw=lw,zorder=7))
 edges.append({'points':pts,'arrow':arrow})
def circle(x,y,r):ax.add_patch(patches.Circle((x,y),r,facecolor='white',edgecolor='black',lw=1.1,zorder=8))
def feature(x,y,name):
 for d in [10,5,0]:rect(x+d,y-d,45,63,'white','border',r=0,lw=.6,z=4)
 for i in range(9):
  for j in range(6):
   fc=C['ego'] if i==0 else C['flow'];fills.add(fc)
   ax.add_patch(patches.Rectangle((x+j*6.5,y+i*6.5),5.6,5.6,facecolor=fc,edgecolor='none',zorder=6))

# No overview/detail duplication: only the executed operators remain.
SHIFT=100
lab(110,126,180,55,'自车 (3)','ego',28)
lab(370,126,180,55,'车流 (8,12)','flow',28)
ar([(200,181),(200,200),(280,200),(280,219)])
ar([(460,181),(460,200),(380,200),(380,219)])
lab(150,220,360,65,'线性投影 + 层归一化\n+ 身份嵌入 Eₖ','embed',25)
ar([(330,286),(330,334)])

# One post-norm layer; residual computation is folded into Add & Norm bars.
rect(130,320,400,275,'white','border',r=21,dash=True,z=1)
tx(557,336,'×1',28)
lab(150,335,360,65,'多头自注意力\n9 个标记 · 4 头','mha',26,True)
lab(150,415,360,35,'残差相加 + 层归一化','norm',24)
lab(150,465,360,50,'Feed Forward','ffn',27)
lab(150,530,360,35,'残差相加 + 层归一化','norm',24)
ar([(330,400),(330,414)]);ar([(330,450),(330,464)]);ar([(330,515),(330,529)])
ar([(330,566),(330,685),(840,685)])
SHIFT=0

# Two temporal layers flow upwards, as in reference 1's attention/FFN hierarchy.
circle(960,685,19);tx(960,685,'+',30)
lab(730,785,220,55,'时间位置编码','pos',25)
ar([(950,812),(960,812),(960,705)])
ar([(960,665),(960,616)])
rect(748,352,440,280,'white','border',r=21,dash=True,z=1)
rect(740,360,440,280,'white','border',r=21,dash=True,z=2)
tx(1208,370,'×2',28)
lab(780,550,360,65,'多头自注意力\n10 个时间步 · 4 头','mha',26,True)
lab(780,500,360,35,'残差相加 + 层归一化','norm',24)
lab(780,435,360,50,'Feed Forward','ffn',27)
lab(780,385,360,35,'残差相加 + 层归一化','norm',24)
ar([(960,550),(960,536)]);ar([(960,500),(960,486)]);ar([(960,435),(960,421)])
lab(1030,785,240,55,'近时偏置 + 填充掩码','norm',24)
ar([(1270,812),(1300,812),(1300,582),(1141,582)])
ar([(960,385),(960,299)])
feature(937.5,235,'H')
ar([(1003,266),(1265,266),(1265,184),(1409,184)])

# The last-frame query/key/value split and one ego skip are the only readout branches.
lab(1410,154,360,60,r'$H_{9,:}\;(9,64)$','ego',29)
ar([(1590,214),(1590,240),(1460,240),(1460,264)])
ar([(1590,240),(1720,240),(1720,264)])
lab(1370,265,180,55,r'$h_e\;(64)$','ego',28)
lab(1630,265,180,55,r'$F\;(8,64)$','flow',28)
ar([(1460,320),(1460,350),(1500,350),(1500,409)])
ar([(1720,320),(1720,350),(1680,350),(1680,409)])
tx(1450,380,'查询',23);tx(1755,380,'键 / 值',23)
lab(1410,410,360,65,'多头交叉注意力 · 4 头','mha',28,True)
ar([(1590,475),(1590,554)])
eq(1675,515,r'c\;(64)',28)
lab(1410,555,360,55,'特征拼接 (128)','concat',28)
ar([(1370,292),(1330,292),(1330,582),(1409,582)])
eq(1360,521,'h_e',26)
ar([(1590,610),(1590,679)])
lab(1410,680,360,65,'分类网络：128→64(ReLU)→1','ffn',25)
ar([(1590,745),(1590,804)])
lab(1410,805,360,60,'Sigmoid','embed',29)
ar([(1590,865),(1590,908)])
eq(1590,940,r'z\in(0,1)',35)

fig.canvas.draw();rr=fig.canvas.get_renderer();fits=[]
for a,x,y,w,h in labels:
 b=a.get_window_extent(rr)
 if b.width>w-18:
  old=a.get_fontsize();a.set_fontsize(old*(w-18)/b.width);fits.append({'text':a.get_text(),'old_pt':old,'new_pt':a.get_fontsize()})
fig.canvas.draw();rr=fig.canvas.get_renderer();geo=[]
for a in texts:
 b=a.get_window_extent(rr).transformed(ax.transData.inverted());geo.append({'text':a.get_text(),'bounds':[b.x0,min(b.y0,b.y1),b.x1,max(b.y0,b.y1)]})
# A native-object scene also rebuilds the corresponding editable PowerPoint.
scene=[]
from matplotlib.colors import to_hex
for obj in ax.patches:
 if isinstance(obj,patches.FancyArrowPatch):continue
 common={'z':obj.get_zorder(),'fill':to_hex(obj.get_facecolor()),'stroke':to_hex(obj.get_edgecolor()) if obj.get_edgecolor()[3]>0 else 'none','strokeWidth':obj.get_linewidth() if obj.get_edgecolor()[3]>0 else 0,'dash':obj.get_linestyle()!='solid' and obj.get_linestyle()!='-'}
 if isinstance(obj,patches.Circle):
  cx,cy=obj.center;radius=obj.radius;scene.append(dict(common,kind='ellipse',x=cx-radius,y=cy-radius,w=2*radius,h=2*radius))
 elif isinstance(obj,patches.FancyBboxPatch):
  scene.append(dict(common,kind='roundRect' if obj.get_boxstyle().rounding_size else 'rect',x=obj.get_x(),y=obj.get_y(),w=obj.get_width(),h=obj.get_height()))
 elif isinstance(obj,patches.Rectangle):
  scene.append(dict(common,kind='rect',x=obj.get_x(),y=obj.get_y(),w=obj.get_width(),h=obj.get_height()))
for obj in texts:
 x,y=obj.get_position();bb=obj.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
 scene.append({'kind':'text','text':obj.get_text(),'z':obj.get_zorder(),'x':x,'y':y,'w':bb.width,'h':abs(bb.height),'fontSize':obj.get_fontsize()/0.72,'bold':obj.get_fontweight()=='bold','align':obj.get_ha()})
(P/'source'/'diagram_scene.json').write_text(json.dumps({'width':W,'height':H,'objects':scene,'edges':edges,'colors':C,'text_geometry':geo},ensure_ascii=False,indent=2),encoding='utf-8')
fig.savefig(P/'SAC-STGR_simple.svg')
with plt.rc_context({'svg.fonttype':'path'}):fig.savefig(P/'SAC-STGR_simple_outlined.svg')
fig.savefig(P/'SAC-STGR_simple.pdf');fig.savefig(P/'SAC-STGR_simple.png',dpi=250)
print(json.dumps({'texts':len(texts),'patches':len(ax.patches),'png_size':[4800,2700]}))
