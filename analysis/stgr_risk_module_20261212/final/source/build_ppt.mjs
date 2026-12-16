import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {execFileSync} from 'node:child_process';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {halfPageLayout} from './half_page_layout.mjs';
const SOURCE=path.dirname(fileURLToPath(import.meta.url));
const DIR=path.dirname(SOURCE);
const R='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies';
const SKILL='C:/Users/lxm/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations';
const {Presentation,PresentationFile}=await import(pathToFileURL(R+'/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs'));
const scene=halfPageLayout(JSON.parse(await fs.readFile(path.join(SOURCE,'diagram_scene.json'),'utf8')));
const SCALE=1;
const p=Presentation.create({slideSize:{width:scene.width,height:scene.height}});
const s=p.slides.add();s.background.fill='#FFFFFF';
const formulaMap=new Map([
 ['$Z\\;(10,9,64)$','Z (10,9,64)'],
 ['$S\\;(10,9,64)$','S (10,9,64)'],
 ['$H\\;(10,9,64)$','H (10,9,64)'],
 ['$H_{9,:}\\;(9,64)$','H₉,: (9,64)'],
 ['$h_e\\;(64)$','hₑ (64)'],
 ['$F\\;(8,64)$','F (8,64)'],
 ['$c\\;(64)$','c (64)'],
 ['$h_e$','hₑ'],
 ['$z\\in(0,1)$','z ∈ (0,1)'],
]);
let n=0;
function nativeText(o){
 const math=o.text.startsWith('$');
 let value=math?formulaMap.get(o.text):o.text;
 if(value===undefined)throw new Error('Unmapped formula '+o.text);
 if(value==='分类网络：128→64(ReLU)→1')value='分类网络\n128→64(ReLU)→1';
 if(value==='近时偏置 + 填充掩码')value='近时偏置+填充掩码';
 const width=o.w,height=o.h;
 const left=o.align==='left'?o.x-2*SCALE:o.align==='right'?o.x-width+2*SCALE:o.x-width/2;
 const a=s.shapes.add({name:'text-'+n++,geometry:'textbox',position:{left,top:o.y-height/2,width,height},fill:'none',line:{fill:'none',width:0}});
 a.text.style={fontSize:'14pt',typeface:'Times New Roman',color:'#000000',bold:o.bold,italic:false,alignment:o.align==='left'?'left':o.align==='right'?'right':'center',verticalAlignment:'middle',autoFit:'none',wrap:'none',insets:0};
 a.text=value.split('\n').map(line=>({runs:(line.match(/[\p{Script=Han}]+|[^\p{Script=Han}]+/gu)||[]).map(run=>({run,style:{typeface:/\p{Script=Han}/u.test(run)?'SimSun':'Times New Roman',fontSize:'14pt',bold:o.bold,italic:false}}))}));
}
const nativeShapes=[];
for(const o of [...scene.objects].sort((a,b)=>a.z-b.z)){
 if(o.kind==='text')continue;
 const shape=s.shapes.add({name:'shape-'+n++,geometry:o.kind,position:{left:o.x,top:o.y,width:o.w,height:o.h},fill:o.fill,line:{fill:o.stroke,width:o.strokeWidth*1.33,style:o.dash?'dashed':'solid'}});
 if(!o.dash && (o.kind==='ellipse' || (o.w>80*SCALE && o.h>28*SCALE)))nativeShapes.push({o,shape});
}
function endpoint(pt){
 let best;
 for(const {o,shape} of nativeShapes){
  const sides={top:[o.x+o.w/2,o.y],bottom:[o.x+o.w/2,o.y+o.h],left:[o.x,o.y+o.h/2],right:[o.x+o.w,o.y+o.h/2]};
  for(const [side,p] of Object.entries(sides)){
   const d=Math.hypot(p[0]-pt[0],p[1]-pt[1]);
   if(d<=3.5*SCALE && (!best || d<best.d))best={shape,side,d};
  }
 }
 return best;
}
let attached=0;
for(const edge of scene.edges){
 const start=endpoint(edge.points[0]),end=endpoint(edge.points.at(-1));
 // Attach straight links; preserve deliberate waypoints for folded paths.
 // PowerPoint otherwise reroutes elbows through neighbouring layers and labels.
 if(edge.points.length===2 && start && end && start.shape!==end.shape){
  const c=s.shapes.connect(start.shape,end.shape,{kind:edge.points.length===2?'straight':'elbow',fromSide:start.side,toSide:end.side,line:{fill:'#000000',width:2*SCALE},tail:edge.arrow?{type:'triangle',width:'med',length:'med'}:{type:'none'}});
  c.bringToFront();attached++;n++;continue;
 }
 for(let i=1;i<edge.points.length;i++){
  const [x1,y1]=edge.points[i-1],[x2,y2]=edge.points[i];
  const backwards=x2<x1 || (x2===x1 && y2<y1);
  const arrow=edge.arrow && i===edge.points.length-1;
  s.shapes.add({name:'edge-'+n++,geometry:'connector',kind:'straight',position:{left:Math.min(x1,x2),top:Math.min(y1,y2),width:Math.abs(x2-x1),height:Math.abs(y2-y1)},fill:'none',line:{fill:'#000000',width:2*SCALE},[backwards?'head':'tail']:arrow?{type:'triangle',width:'med',length:'med'}:{type:'none'}});
 }
}
for(const o of scene.objects.filter(o=>o.kind==='text'))nativeText(o);
s.speakerNotes.text=await fs.readFile(path.join(DIR,'speaker_notes.txt'),'utf8');
const build=path.join(DIR,'.build');await fs.mkdir(build,{recursive:true});
const candidate=path.join(build,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
execFileSync(R+'/python/python.exe',[path.join(SOURCE,'group_pptx.py'),candidate],{stdio:'inherit'});
await fs.writeFile(path.join(build,'presentation.proto.json'),JSON.stringify(p.toProto()));
process.env.RUNTIME_NODE_MODULES=R+'/node/node_modules';
const {finalizePresentation}=await import(pathToFileURL(SKILL+'/container_tools/artifact_tool_utils.mjs'));
// Finalizer uses a local temporary directory because Windows realpath rejects WSL UNC.
const temp=await fs.mkdtemp(path.join(os.tmpdir(),'codex-risk-final-'));
await fs.mkdir(path.join(temp,'output'));await fs.mkdir(path.join(temp,'private'));
await fs.copyFile(candidate,path.join(temp,'candidate.pptx'));
const result=await finalizePresentation({workspaceDir:temp,candidatePath:path.join(temp,'candidate.pptx'),finalPath:path.join(temp,'output','final.pptx'),
 pythonExecutable:R+'/python/python.exe',integrityValidatorPath:SKILL+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:SKILL+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','18288000,10287000','--validate-heading-fit'],explicitTotalSlideCount:1,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],
 fontPolicy:{basis:'design',families:['SimSun','Times New Roman']},verifyArtifactToolImport:true,receiptPath:path.join(temp,'private','validation.json')});
await fs.copyFile(path.join(temp,'output','final.pptx'),path.join(DIR,'SAC-STGR时空风险预测框架.pptx'));
await fs.copyFile(path.join(temp,'private','validation.json'),path.join(build,'validation.json'));
const relative=path.relative(os.tmpdir(),temp);
if(relative.startsWith('codex-risk-final-')&&!relative.includes(path.sep)&&!relative.startsWith('..'))await fs.rm(temp,{recursive:true});
console.log(JSON.stringify(result));
console.log('Native objects: '+n+'; shape-attached connectors: '+attached);
