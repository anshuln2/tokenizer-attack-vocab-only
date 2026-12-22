const byId=id=>document.getElementById(id);
const coords=(g,s,w)=>[46+248*(s+w/2),240-215*w];
const palette=['#440154','#481b6d','#46327e','#3f4788','#365c8d','#2e6e8e','#277f8e','#21918c','#1fa187','#2db27d','#4ac16d','#73d055','#a0da39','#d0e11c','#fde725'];
const seeds=byId('trial'),budget=byId('budget');
const labels=['Random','Mutation only','Genetic'];
let units, data, request=0;
const cache=new Map();
async function switchGrid(u){
 const token=++request;
 units=u;data=null;
 byId('overview').src='../plots/search_winners_'+u+'.webp';
 byId('coarse').setAttribute('aria-pressed',u===100);
 byId('fine').setAttribute('aria-pressed',u!==100);
 const n=u===100?1000:50;
 const seed=Math.min(Number(seeds.value)||7304,7300+n);
 seeds.replaceChildren();
 for(let i=1;i<=n;i++)seeds.add(new Option(7300+i,7300+i));
 seeds.value=seed;
 byId('plots').textContent='Loading candidates…';
 try{
  if(!cache.has(u)){
   const r=await fetch('candidates_'+u+'.bin');
   if(!r.ok)throw Error('Could not load the search data.');
   const buf=await r.arrayBuffer();
   const a=u===100?new Uint8Array(buf):new Uint32Array(buf);
   if(a.length!==n*3*128*3)throw Error('Unexpected candidate count.');
   cache.set(u,a);
  }
  if(token===request){data=cache.get(u);render();}
 }catch(e){if(token===request)byId('plots').textContent=e.message}
}
const star=Array.from({length:10},(_,i)=>{
 const [x,y]=coords(.5,.3,.2),r=i%2?3.6:9;
 return [x+r*Math.sin(i*Math.PI/5),y-r*Math.cos(i*Math.PI/5)].join(',');
}).join(' ');
let grid='';
for(let i=0;i<3;i++)for(let j=0;j<5;j++){
 const [a,b]=[1,2].map(k=>{
  const p=[0,0,0];p[i]=j/5;p[(i+k)%3]=1-j/5;
  return coords(...p);
 });
 grid+='<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+(j?'#d9e3ed':'#788fa5')+'"/>';
}
function render(){
 if(!data)return;
 const t=Number(budget.value);
 byId('count').textContent=t+' / 128';
 byId('plots').innerHTML=labels.map((label,m)=>{
  let dots='',best=-1,ring='',shares='',first;
  for(let i=0;i<t;i++){
   const pos=(((Number(seeds.value)-7301)*3+m)*128+i)*3;
   const score=data[pos],g=data[pos+1],s=data[pos+2],w=units-g-s;
   const [x,y]=coords(g/units,s/units,w/units);
   const pt='cx="'+x+'" cy="'+y+'"';
   const mix=[g,s,w].map(v=>(100*v/units).toFixed(units===100?0:2)).join(' / ');
   dots+='<circle '+pt+' r="3.6" fill="'+palette[score-10]+'" stroke="#233a50" stroke-width=".45"><title>#'+(i+1)+' · '+mix+'% · '+score+'/24</title></circle>';
   if(score>best){best=score;first=i+1;shares=mix;ring='<circle '+pt+' r="10" fill="none" stroke="#152a40" stroke-width="2"/>'}
  }
  return '<div><b>'+label+'</b><svg viewBox="0 0 340 276" role="img" aria-label="'+label+' candidates">'+grid+
    '<g text-anchor="middle" font-size="14" fill="#19384c"><text x="170" y="16">Weather</text><text x="46" y="264">Garden</text><text x="294" y="264">Sailing</text></g>'+
    dots+'<g pointer-events="none">'+ring+'<polygon points="'+star+'" fill="#ed4820" stroke="white"/></g></svg><strong>'+best+'/24 · evaluation '+first+'</strong><br><small>'+shares+'%</small></div>';
 }).join('');
}
seeds.onchange=budget.oninput=render;
for(const n of [16,32,64,128]){const b=document.createElement('button');b.textContent=n;b.onclick=()=>{budget.value=n;render()};byId('steps').append(b)}
for(const [i,c] of palette.entries())byId('scale').innerHTML+='<span style="background:'+c+';color:'+(i<8?'white':'#132d3b')+'">'+(10+i)+'</span>';
