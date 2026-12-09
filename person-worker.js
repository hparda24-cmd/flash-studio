// MODNet portrait matting: estimates a soft alpha matte, including fine hair edges.
// The original photo is never regenerated; the matte is used only for local light compositing.
import { AutoModel, AutoProcessor, RawImage, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
env.allowLocalModels = false;
let model = null, processor = null;
async function load() {
  const progress_callback = p => {
    if (p.status === 'progress' && p.total) postMessage({type:'progress',file:p.file,loaded:p.loaded,total:p.total});
  };
  processor = await AutoProcessor.from_pretrained('Xenova/modnet');
  model = await AutoModel.from_pretrained('Xenova/modnet', {
    dtype: 'fp32',
    device: 'wasm',
    progress_callback
  });
  postMessage({type:'ready'});
}
self.onmessage = async e => {
  const m=e.data;
  try {
    if(m.type==='segment'){
      if(!model || !processor) await load();
      const rgb=new Uint8Array(m.width*m.height*3);
      for(let i=0,j=0;i<m.rgba.length;i+=4,j+=3){
        rgb[j]=m.rgba[i]; rgb[j+1]=m.rgba[i+1]; rgb[j+2]=m.rgba[i+2];
      }
      const image=new RawImage(rgb,m.width,m.height,3);
      const {pixel_values}=await processor(image);
      const {output}=await model({input:pixel_values});
      // MODNet predicts a continuous alpha matte, not a hard person/background class.
      const matte=await RawImage.fromTensor(output[0].mul(255).clamp(0,255).to('uint8')).resize(m.width,m.height);
      const data=new Uint8Array(matte.data);
      postMessage({type:'mask',id:m.id,width:matte.width,height:matte.height,data},[data.buffer]);
    }
  } catch(err){postMessage({type:'error',id:m.id,message:String(err?.message||err)});}
};
