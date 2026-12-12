// Face landmark detection only. Original photo pixels are never replaced or regenerated.
import { FaceLandmarker, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
let landmarkerPromise=null;
async function getLandmarker(){
 if(!landmarkerPromise){
  landmarkerPromise=(async()=>{
   const vision=await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
   return FaceLandmarker.createFromOptions(vision,{
    baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'},
    runningMode:'IMAGE',numFaces:1,
    outputFaceBlendshapes:false,outputFacialTransformationMatrixes:false
   });
  })();
 }
 return landmarkerPromise;
}
const oval=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
self.onmessage=async e=>{
 const m=e.data;if(m.type!=='detectFace')return;
 try{
  const detector=await getLandmarker();
  const result=detector.detect(m.bitmap);
  m.bitmap.close();
  if(!result.faceLandmarks?.length){postMessage({type:'faceNone',id:m.id});return;}
  const width=m.width,height=m.height;
  const canvas=new OffscreenCanvas(width,height),ctx=canvas.getContext('2d');
  ctx.fillStyle='#fff';ctx.beginPath();
  const pts=oval.map(i=>result.faceLandmarks[0][i]);
  ctx.moveTo(pts[0].x*width,pts[0].y*height);
  for(let i=1;i<pts.length;i++)ctx.lineTo(pts[i].x*width,pts[i].y*height);
  ctx.closePath();ctx.fill();
  const raw=ctx.getImageData(0,0,width,height).data,mask=new Uint8Array(width*height);
  for(let i=0;i<mask.length;i++)mask[i]=raw[i*4+3];
  postMessage({type:'faceMask',id:m.id,width,height,data:mask},[mask.buffer]);
 }catch(err){try{m.bitmap?.close()}catch(_){}postMessage({type:'faceError',id:m.id,message:String(err?.message||err)});}
};