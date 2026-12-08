// Local-only depth estimation worker. Photo pixels are processed in this browser worker.
import { pipeline, env, RawImage } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
env.allowLocalModels = false;
const MODEL = 'onnx-community/depth-anything-v2-small';
let estimator = null, device = null;
async function load() {
  try {
    const adapter = await self.navigator.gpu?.requestAdapter();
    device = adapter && adapter.features.has('shader-f16') ? 'webgpu' : 'wasm';
  } catch { device = 'wasm'; }
  const progress = p => {
    if (p.status === 'progress' && p.total) postMessage({type:'progress',file:p.file,loaded:p.loaded,total:p.total});
  };
  try {
    estimator = await pipeline('depth-estimation', MODEL, {device, dtype:device==='webgpu'?'fp16':'q8', progress_callback:progress});
  } catch (err) {
    if (device !== 'webgpu') throw err;
    device='wasm';
    estimator=await pipeline('depth-estimation',MODEL,{device,dtype:'q8',progress_callback:progress});
  }
  postMessage({type:'ready',device});
}
self.onmessage = async e => {
  const m=e.data;
  try {
    if(m.type==='load'){if(!estimator) await load(); else postMessage({type:'ready',device});}
    if(m.type==='estimate'){
      if(!estimator) await load();
      const rgb=new Uint8Array(m.width*m.height*3);
      for(let i=0,j=0;i<m.rgba.length;i+=4,j+=3){rgb[j]=m.rgba[i];rgb[j+1]=m.rgba[i+1];rgb[j+2]=m.rgba[i+2];}
      const t0=performance.now();
      const out=await estimator(new RawImage(rgb,m.width,m.height,3));
      const t=out.predicted_depth,[h,w]=t.dims,data=Float32Array.from(t.data);
      postMessage({type:'depth',id:m.id,width:w,height:h,data,ms:performance.now()-t0,device},[data.buffer]);
    }
  } catch(err){postMessage({type:'error',id:m.id,message:String(err?.message||err)});}
};