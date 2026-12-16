// Compact half-slide layout with 14 pt text and explicitly orthogonal connectors.
export function halfPageLayout(base){
 const objects=[],edges=[],C=base.colors;
 function box(x,y,w,h,fill='white',dash=false,z=3,kind='roundRect'){
  objects.push({kind,x,y,w,h,fill:C[fill]||fill,stroke:C.border,strokeWidth:0.8,dash,z});
 }
 function text(x,y,w,h,value,bold=false){objects.push({kind:'text',x,y,w,h,text:value,fontSize:56/3,bold,align:'center',z:20});}
 function lab(x,y,w,h,value,fill,bold=false){box(x,y,w,h,fill);text(x+w/2,y+h/2,w-12,h-2,value,bold);}
 function ar(points){
  for(let i=1;i<points.length;i++)if(points[i][0]!==points[i-1][0] && points[i][1]!==points[i-1][1])throw new Error('Non-orthogonal connector');
  edges.push({points,arrow:true});
 }
 lab(30,260,100,36,'自车 (3)','ego');lab(170,260,140,36,'车流 (8,12)','flow');
 ar([[80,296],[80,306],[120,306],[120,318]]);ar([[240,296],[240,306],[220,306],[220,318]]);
 lab(40,318,260,56,'线性投影 + 层归一化\n+ 身份嵌入 Eₖ','embed');ar([[170,374],[170,410]]);
 box(30,398,280,238,'white',true,1);text(326,410,45,28,'×1');
 lab(45,410,250,46,'多头自注意力\n9 个标记 · 4 头','mha',true);
 lab(45,478,250,34,'残差相加 + 层归一化','norm');
 lab(45,534,250,32,'Feed Forward','ffn');
 lab(45,588,250,34,'残差相加 + 层归一化','norm');
 ar([[170,456],[170,478]]);ar([[170,512],[170,534]]);ar([[170,566],[170,588]]);
 ar([[170,622],[170,700],[465,700]]);
 objects.push({kind:'ellipse',x:465,y:680,w:40,h:40,fill:'white',stroke:'#000000',strokeWidth:1.2,dash:false,z:8});text(485,700,36,36,'+');
 lab(360,758,250,36,'时间位置编码','pos');ar([[485,758],[485,720]]);
 ar([[485,680],[485,640]]);
 box(353,412,280,234,'white',true,1);box(345,420,280,234,'white',true,2);text(602,402,45,28,'×2');
 lab(360,594,250,46,'多头自注意力\n10 个时间步 · 4 头','mha',true);
 lab(360,540,250,32,'残差相加 + 层归一化','norm');
 lab(360,486,250,32,'Feed Forward','ffn');
 lab(360,432,250,32,'残差相加 + 层归一化','norm');
 ar([[485,594],[485,572]]);ar([[485,540],[485,518]]);ar([[485,486],[485,464]]);
 lab(355,815,250,36,'近时偏置+填充掩码','norm');ar([[605,833],[646,833],[646,617],[610,617]]);
 ar([[485,432],[485,359]]);
 for(const d of [10,5,0])box(464+d,296-d,45,63,'white',false,4,'rect');
 for(let i=0;i<9;i++)for(let j=0;j<6;j++)objects.push({kind:'rect',x:464+j*6.5,y:296+i*6.5,w:5.6,h:5.6,fill:C[i===0?'ego':'flow'],stroke:'none',strokeWidth:0,dash:false,z:6});
 ar([[519,327],[655,327],[655,253],[695,253]]);
 lab(695,233,240,40,'$H_{9,:}\\;(9,64)$','ego');
 ar([[815,273],[815,296],[730,296],[730,320]]);ar([[815,296],[875,296],[875,320]]);
 lab(670,320,120,36,'$h_e\\;(64)$','ego');lab(810,320,130,36,'$F\\;(8,64)$','flow');
 ar([[730,356],[730,374],[750,374],[750,435]]);ar([[875,356],[875,435]]);
 text(710,400,75,28,'查询');text(918,400,70,28,'键 / 值');
 lab(695,435,240,50,'多头交叉注意力\n4 头','mha',true);
 ar([[815,485],[815,555]]);text(895,515,100,30,'$c\\;(64)$');
 lab(695,555,240,40,'特征拼接 (128)','concat');
 ar([[670,338],[655,338],[655,575],[695,575]]);text(675,520,36,30,'$h_e$');
 ar([[815,595],[815,660]]);lab(695,660,240,50,'分类网络\n128→64(ReLU)→1','ffn');
 ar([[815,710],[815,770]]);lab(695,770,240,36,'Sigmoid','embed');
 ar([[815,806],[815,824]]);text(815,845,180,30,'$z\\in(0,1)$');
 return {width:1920,height:1080,objects,edges,colors:C};
}
