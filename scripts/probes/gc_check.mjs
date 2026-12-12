import { LSTMNet, V } from './p112_lstm.mjs';
const net = new LSTMNet(777);
const stateIds = [V.get('sha7'), V.get('shan3'), V.get('tao2')];
const histIds = [V.get('sha5')];
const acts = [new Float64Array(23), new Float64Array(23), new Float64Array(23)];
for (let n=0;n<3;n++){ for(let e=0;e<16;e++) acts[n][e]=0.3*Math.sin(n+e); for(let f=0;f<7;f++) acts[n][16+f]=0.2*(f+1); }
const cardIds=[V.get('sha7'),V.get('shan3'),V.get('tao2')];
const chosen=1, target=0.7;
const fwd=()=>{ const c=net.forward(stateIds,histIds,acts); c.cardIds=cardIds; return c; };
const lossOf=()=>{ const c=fwd(); const e=c.q[chosen]-target; return e*e; };
const eps=1e-5, lr=1e-4;
const hits=[];
const probes=[['W3',0],['W3',10],['W3',50],['W1',0],['W1',500],['W1',3000],['Wx',5],['Wx',1000],['Wx2',5],['b1',3]];
for (const [key,idx] of probes){
  const arr=net[key]; if(!arr||idx>=arr.length) continue;
  const o=arr[idx];
  arr[idx]=o+eps; const up=lossOf();
  arr[idx]=o-eps; const dn=lossOf();
  arr[idx]=o;
  const num=(up-dn)/(2*eps);
  const before=arr[idx];
  const c=fwd(); net.trainStep(c,chosen,target,lr);
  const after=arr[idx];
  const ana=(before-after)/lr;
  if (Math.abs(num)>1e-9) hits.push({key,idx,num:+num.toFixed(6),ana:+ana.toFixed(6),ratio:+(ana/num).toFixed(3)});
}
console.log('梯度校验（有梯度参数）:'); for(const h of hits) console.log(' ',JSON.stringify(h));
