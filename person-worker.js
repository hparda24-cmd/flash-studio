// MODNet portrait matting. Original photo pixels are never regenerated.
import { pipeline, env, RawImage } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
env.allowLocalModels = false;
let matting = null;
async function load() {
  matting = await pipeline('background-removal', 'Xenova/modnet', {
    dtype: 'fp32',
    device: 'wasm',
    progress_callback: p => {
      if (p.status === 'progress' && p.total) {
        postMessage({type:'progress',file:p.file,loaded:p.loaded,total:p.total});
      }
    }
  });
  postMessage({type:'ready'});
}
self.onmessage = async e => {
  const m=e.data;
  try {
    if(m.type!=='segment') return;
    if(!matting) await load();
    const rgb=new Uint8Array(m.width*m.height*3);
    for(let i=0,j=0;i<m.rgba.length;i+=4,j+=3){
      rgb[j]=m.rgba[i]; rgb[j+1]=m.rgba[i+1]; rgb[j+2]=m.rgba[i+2];
    }
    const image=new RawImage(rgb,m.width,m.height,3);
    const result=await matting(image);
    if(!result || !result[0]) throw new Error('MODNetからマスクが返りませんでした');
    const mask=result[0];
    const channels=mask.channels || Math.round(mask.data.length/(mask.width*mask.height));
    const data=new Uint8Array(mask.width*mask.height);
    for(let i=0;i<data.length;i++){
      // The background-removal pipeline returns RGBA; alpha is channel 3.
      // If a grayscale matte is returned, use channel 0.
      data[i]=mask.data[i*channels+(channels>=4?3:0)];
    }
    postMessage({type:'mask',id:m.id,width:mask.width,height:mask.height,data},[data.buffer]);
  } catch(err){
    postMessage({type:'error',id:m.id,message:String(err?.stack||err?.message||err)});
  }
};
