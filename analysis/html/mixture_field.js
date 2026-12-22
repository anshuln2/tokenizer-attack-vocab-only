(()=>{
const root=document.getElementById('mixField')
root.innerHTML=`<style>#mixField canvas{width:100%;cursor:crosshair}#mixField .maps{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr));gap:10px}</style>
<div class="tools"><select id="mix-method"><option>V1</option><option selected>V2</option></select>
<button id="mix-reset">Full simplex</button><button id="mix-truth">Zoom to target</button>
<label>Zoom <input type="range" id="mix-zoom" min="1" max="12" value="1"></label>
<label><input type="checkbox" id="mix-rings" checked> Mean uncertainty</label></div>
<p>Click either map to select an input. Zoom centers on the selection. The starting selection is the target. Garden is at left, Sailing at right and Weather above.</p>
<strong id="mix-read"></strong>
<div class="maps"><div><h3>Noiseless LP</h3><canvas id="mix-raw"></canvas><span id="mix-a"></span></div>
<div><h3>Mean sampled LP</h3><canvas id="mix-sample"></canvas><span id="mix-b"></span></div></div>
<p>Gold arrows are capped at 0.83 percentage points. The pink segment shows the uncapped selected step. White dots mark steps below 0.025 points. White, cyan and pink contours enclose at most 0, 1 and 2 misses. Each sampled arrow averages 128 independent proposals at the same input. At 4× zoom, thin rings show approximate 95% uncertainty in uncapped mean endpoints.</p>`
const get=id=>document.getElementById('mix-'+id)
let generation=0
window.drawMixtureField=async function(tag){
 const turn=++generation
 get('read').textContent='Loading field…'
 for(const id of ['raw','sample'])get(id).width=1800
 get('a').textContent=get('b').textContent=''
 try{
 const response=await fetch('field_'+tag+'.json',{cache:'no-cache'})
 if(!response.ok)throw Error(response.status)
 const rows=await response.json()
 if(turn!==generation)return
 const h=Math.sqrt(.75),project=a=>[a[1]+a[2]/2,a[2]*h],coords=rows.map(r=>project(r[0])),bg=new Image()
let selected=rows.findIndex(r=>r[0].join('_')===tag),box;
const fmt=a=>a.map(v=>v.toFixed(3)).join(' / ')
function select(g,s,z){selected=rows.findIndex(r=>r[0][0]===g&&r[0][1]===s);get('zoom').value=z;draw()}
function draw(){
 const j=get('method').selectedIndex,z=Number(get('zoom').value),center=coords[selected],item=rows[selected],w=105/z,t=(100*h+5)/z;
 const x0=Math.max(-2.5,Math.min(102.5-w,center[0]-w/2)),y0=Math.max(-2.5,Math.min(100*h+2.5-t,center[1]-t/2))
 box=[x0,y0,w,t]
 get('read').textContent='Garden / Sailing / Weather = '+item[0].join(' / ')+'%   ·   '+item[1]+' missing   ·   '+z+'×'
 for(let k=0;k<2;k++){
 const c=get(k?'sample':'raw'),ctx=c.getContext('2d'),scale=1800/w,view=p=>[(p[0]-x0)*scale,(t+y0-p[1])*scale]
 c.width=1800;c.height=Math.round(t*scale)
 if(!bg.naturalWidth)continue
 ctx.drawImage(bg,(-2.5-x0)*scale,(t+y0-100*h-2.5)*scale,105*scale,(100*h+5)*scale)

 function line(x,y,u,v,color,size){ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.strokeStyle=color;ctx.lineWidth=size;ctx.stroke()}
 function ring(r,at){
   const [a,b,d]=r[4][j],v=Math.hypot(a-d,2*b),rad=s=>Math.sqrt(Math.max(0,5.991*s/2))*scale
   ctx.beginPath();ctx.ellipse(...view(at),rad(a+d+v),rad(a+d-v),-.5*Math.atan2(2*b,a-d),0,Math.PI*2);ctx.strokeStyle='white';ctx.lineWidth=1.8;ctx.stroke()
 }
 for(let i=0;i<rows.length;i++){
   const r=rows[i],p=coords[i],[x,y]=view(p)
   if(x<0||x>c.width||y<0||y>c.height||!r[2+k])continue
   const q=project(r[2+k][j]),dx=q[0]-p[0],dy=p[1]-q[1],n=Math.hypot(dx,dy)
   if(k&&get('rings').checked&&(i===selected||(z>=4&&n<=.83)))ring(r,q)
   if(n<.025){ctx.fillStyle='white';ctx.beginPath();ctx.arc(x,y,Math.min(6,2.5*z),0,Math.PI*2);ctx.fill();continue}
   const len=Math.min(.83,n)*scale,u=dx/n,v=dy/n,X=x+len*u,Y=y+len*v,l=Math.min(5*Math.sqrt(z),.42*len)
   for(const [col,sw] of [['#122a38',2+2*Math.sqrt(z)],['#ffd24b',2*Math.sqrt(z)]]){
     line(x,y,X,Y,col,sw)
     for(const sign of [-1,1])line(X,Y,X-l*u+sign*.62*l*v,Y-l*v-sign*.62*l*u,col,sw)
   }
 }
 const [x,y]=view(center),out=get(k?'b':'a')
 if(item[2+k]){
    const a=item[2+k][j],p=project(a),[X,Y]=view(p),n=Math.hypot(X-x,Y-y)/scale
    line(x,y,X,Y,'#152533',9);line(x,y,X,Y,'#ff93d0',5);ctx.fillStyle='#ff93d0';ctx.fillRect(X-7,Y-7,14,14)
    out.textContent='Proposal (%) '+fmt(a)+' · Step '+n.toFixed(3)+' pp'
 }else out.textContent='Awaiting sampled results for this input.'
 ctx.beginPath();ctx.arc(x,y,12,0,Math.PI*2);ctx.lineWidth=5;ctx.strokeStyle='#ff93d0';ctx.stroke()
 }
}
for(const id of ['raw','sample'])get(id).onclick=e=>{
 const rect=e.currentTarget.getBoundingClientRect(),[x,y,w,t]=box,a=x+w*(e.clientX-rect.left)/rect.width,b=y+t*(1-(e.clientY-rect.top)/rect.height)
 let best=Infinity;coords.forEach(([X,Y],i)=>{let d=(X-a)**2+(Y-b)**2;if(d<best){best=d;selected=i}});draw()
}
get('method').onchange=get('rings').onchange=get('zoom').oninput=draw
get('reset').onclick=()=>{get('zoom').value=1;draw()}

const [g,s]=tag.split('_').map(Number)
get('truth').onclick=()=>select(g,s,6)
bg.onload=()=>{if(turn===generation)draw()}
bg.src='../plots/mixture_fields/'+tag+'.webp'
}catch(error){if(turn===generation)get('read').textContent='Could not load this field. Open the report on the forwarded HTTP port.'}
}
})()
