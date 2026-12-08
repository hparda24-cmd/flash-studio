// Local person/background segmentation with a feathered edge. Photo pixels stay on-device.
import { pipeline, env, RawImage } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
env.allowLocalModels = false;
const MODEL = 'Xenova/segformer-b0-finetuned-ade-512-512';
let segmenter = null;
async function load() {
  const progress = p => {
    if (p.status === 'progress' && p.total) postMessage({type:'progress',file:p.file,loaded:p.loaded,total:p.total});
  };
  segmenter = await pipeline('image-segmentation', MODEL, {device:'wasm',dtype:'q8',progress_callback:progress});
  postMessage({type:'ready'});
}
function featherMask(input, width, height) {
  const n=input.length, src=new Float32Array(n);
  let max=0;
  for(let i=0;i<n;i++) if(input[i]>max) max=input[i];
  const scale=max<=1.5?255:1;
  for(let i=0;i<n;i++) src[i]=Math.max(0,Math.min(255,input[i]*scale));
  // Two inexpensive box-blur passes soften the matte edge without shrinking the subject.
  const radius=4, tmp=new Float32Array(n), out=new Uint8Array(n);
  for(let y=0;y<height;y++) for(let x=0;x<width;x++){
    let sum=0,count=0;
    for(let k=-radius;k<=radius;k++){const xx=x+k;if(xx>=0&&xx<width){sum+=src[y*width+xx];count++;}}
    tmp[y*width+x]=sum/count;
  }
  for(let y=0;y<height;y++) for(let x=0;x<width;x++){
    let sum=0,count=0;
    for(let k=-radius;k<=radius;k++){const yy=y+k;if(yy>=0&&yy<height){sum+=tmp[yy*width+x];count++;}}
    out[y*width+x]=Math.round(sum/count);
  }
  return out;
}
self.onmessage = async e => {
  const m=e.data;
  try {
    if(m.type==='load'){if(!segmenter) await load(); else postMessage({type:'ready'});}
    if(m.type==='segment'){
      if(!segmenter) await load();
      const rgb=new Uint8Array(m.width*m.height*3);
      for(let i=0,j=0;i<m.rgba.length;i+=4,j+=3){rgb[j]=m.rgba[i];rgb[j+1]=m.rgba[i+1];rgb[j+2]=m.rgba[i+2];}
      const result=await segmenter(new RawImage(rgb,m.width,m.height,3));
      const person=result.find(x=>String(x.label).toLowerCase()==='person');
      if(!person) throw new Error('人物を検出できませんでした');
      const mask=person.mask;
      const data=featherMask(mask.data,mask.width,mask.height);
      postMessage({type:'mask',id:m.id,width:mask.width,height:mask.height,data},[data.buffer]);
    }
  } catch(err){postMessage({type:'error',id:m.id,message:String(err?.message||err)});}
};