// Local person/background segmentation. Image pixels never leave this browser.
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
      const data=new Uint8Array(mask.data.length);
      for(let i=0;i<data.length;i++) data[i]=Math.max(0,Math.min(255,Math.round(mask.data[i])));
      postMessage({type:'mask',id:m.id,width:mask.width,height:mask.height,data},[data.buffer]);
    }
  } catch(err){postMessage({type:'error',id:m.id,message:String(err?.message||err)});}
};