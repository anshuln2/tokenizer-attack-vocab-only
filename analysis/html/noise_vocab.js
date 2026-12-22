async function explore(){
 const response=await fetch('noise_vocab.json');
 if(!response.ok) throw Error('Could not load the vocabulary data.');
 const {target,words,truth,seeds,alpha,alphaId,vocab,vocabId}=await response.json();
 const modes=['Sampled','Rounded weights','Exact weights'];
 const sets=vocab.map(ids=>new Set(ids.map(i=>words[i])));
 const gold=new Set(target);
 const tokens=xs=>xs.map(s=>'<code>'+s+'</code>').join(' ')||'—';
 const meanPath=ids=>{
   const total=[0,0,0];
   return ids.map((id,i)=>alpha[id].map((x,k)=>(total[k]+=x)/(i+1)));
 };
 const means=alphaId.map(mode=>mode.map(method=>method.map(meanPath)));
 const point=([g,s,w])=>[46+252*s+126*w,247-218.24*w];
 const xy=v=>point(v).map(x=>x.toFixed(2)).join(',');
 const circle=(v,r,fill,stroke)=>'<circle cx="'+point(v)[0]+'" cy="'+point(v)[1]+'" r="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="1.4"/>';
 const path=(vs,color,width,opacity)=>'<polyline points="'+vs.map(xy).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" opacity="'+opacity+'"/>';
 const corners=[[1,0,0],[0,1,0],[0,0,1]];
 let grid=path([...corners,corners[0]],'#798b9e',1,1);
 for(let i=0;i<3;i++) for(let r=1;r<5;r++){
   grid+=path([1,2].map(j=>corners[i].map((x,k)=>x*r/5+corners[(i+j)%3][k]*(1-r/5))),'#dce6ee',1,1);
 }
 const peak=point(truth);
 const star='<polygon fill="#d53733" stroke="white" stroke-width="1" points="'+Array.from({length:10},(_,i)=>{
   const a=i*Math.PI/5,r=i%2?4:10;
   return [peak[0]+r*Math.sin(a),peak[1]-r*Math.cos(a)].join(',');
 }).join(' ')+'"/>';
 function simplex(b,m,k,t,average){
   let ink='';
   for(const i of k<0?seeds.map((_,i)=>i):[k]){
     const init=summary.starts[i];
     const line=average?means[b][m][i].slice(0,t):alphaId[b][m][i].slice(0,t).map(id=>alpha[id]);
     const last=line.at(-1);
     if(k<0){
       ink+=path([init,last],'#788fa5',1,.42);
     }else{
       ink+=path([init,...line],'#507794',1,.32);
       const seen=new Set();
       for(let n=line.length-1;n>=0;n--){
         const pos=xy(line[n]);
         if(seen.has(pos)) continue;
         seen.add(pos);
         const u=Math.log(n+1)/Math.log(2000);
         ink+=circle(line[n],2.3,'hsl('+(271-101*u)+',65%,40%)','none');
       }
     }
     ink+=circle(init,4,'white','#243f53')+circle(last,4.5,'#122c41','white');
   }
   const label=average?'Running average':'Current estimate';
   return '<svg viewBox="0 0 344 280" role="img" aria-label="V'+m+' '+label+'"><g text-anchor="middle" fill="#18384a" font-size="14"><text x="172" y="16">Weather</text><text x="46" y="267">Garden</text><text x="298" y="267">Sailing</text></g>'+grid+ink+star+'</svg>';
 }
 const summary=await (await fetch('no_sampling.json')).json();
 const pick=el('viewseed');
 seeds.forEach((seed,i)=>pick.add(new Option(seed,i)));
 pick.value='3';
 el('gold').innerHTML=tokens(target);
 const fmt=v=>v.map(x=>(100*x).toFixed(1)).join(' / ');
 function render(){
   const k=+pick.value,b=+el('mode').value,t=+el('tick').value;
   el('number').value=t;
   el('viewnote').textContent=k<0?'All ten starts. Each line connects one start directly to its estimate at the selected update.':'Seed '+seeds[k]+'. Each line follows the trajectory through update '+t+'. Purple marks early visits and teal marks later ones.';
   for(const avg of [0,1])el(avg?'avg':'raw').innerHTML=[0,1,2].map(m=>simplex(b,m,k,t,avg)).join('');
   let heat='',diff='';
   for(let a=0;a<3;a++)for(let m=0;m<3;m++){
     const vs=vocabId[a][m].map(row=>sets[row[t-1]]);
     const full=vs.filter(v=>target.every(s=>v.has(s))).length;
     const count=target.map(s=>vs.filter(v=>!v.has(s)).length);
     const hot=n=>'background:rgba(188,66,23,'+n/10+');color:'+(n>=7?'white':'#263f55');
     heat+='<tr><td>'+modes[a]+' V'+m+'</td>'+count.map((n,i)=>'<td title="'+target[i]+' missing in '+n+' of 10" style="'+hot(n)+'">'+(n||'·')+'</td>').join('')+'<td>'+full+'</td></tr>';
     if(a!==b)continue;
     const ks=k<0?seeds.map((_,i)=>i):[k];
     for(const i of ks){
       const v=vs[i],lost=target.filter(s=>!v.has(s)),extra=[...v].filter(s=>!gold.has(s));
       const curr=alpha[alphaId[a][m][i][t-1]];
       diff+='<tr><td>V'+m+' · '+seeds[i]+'</td><td>'+fmt(curr)+'</td><td>'+(24-lost.length)+'/24</td><td class="lost">'+tokens(lost)+'</td><td class="extra">'+tokens(extra)+'</td></tr>';
     }
   }
   el('diff').innerHTML=diff;
   el('heat').innerHTML='<thead><tr><th>Update '+t+'</th>'+target.map(s=>'<th>'+s+'</th>').join('')+'<th>Full</th></tr></thead><tbody>'+heat+'</tbody>';
 }
 el('tick').oninput=render;
 el('number').onchange=e=>{el('tick').value=Math.round(+e.target.value)||1;render()};
 for(const x of [pick,el('mode')])x.onchange=render;
 for(const n of [1,5,14,100,2000]){const btn=document.createElement('button');btn.textContent=n;btn.onclick=()=>{el('tick').value=n;render()};el('jumps').append(btn)}
 render();
}
explore().catch(error=>el('viewnote').textContent=error.message);
