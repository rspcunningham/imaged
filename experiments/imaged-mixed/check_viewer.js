const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),zlib=require('node:zlib');
const doc=fs.readFileSync('results/compare.html','utf8');
const script=doc.split('<script>')[1].split('</script>')[0];
const json=doc.split('id="data" type="application/json">')[1].split('</script>')[0];
const data=JSON.parse(json);
assert.equal(data.pairs.length,128);assert.equal(data.charts.length,5);
for(const pair of data.pairs){
  const raw=zlib.inflateSync(Buffer.from(pair.values,'base64'));
  assert.equal(raw.length,5*2*48*48*4);
  assert.equal(pair.scores.length,5)
}
let draws=0,plots=0;
for(const s of data.charts){
 assert.equal(s.imgs.length,5);
 for(const [w,h,v] of s.imgs)assert.equal(zlib.inflateSync(Buffer.from(v,'base64')).length,w*h)
}
const c={createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)}},
 putImageData(a){assert.equal(a.data[3],255);plots++},
 drawImage(img,x,y,w,h){assert(x>=0&&y>=0&&x+w<=img.width+.001&&y+h<=img.height+.001);draws++}};
const nodes={};
function el(){return {setAttribute(){},style:{setProperty(){}},append(){},appendChild(){},getContext:()=>c,value:'0'}}
const document={createElement:el,getElementById:id=>nodes[id]??=el()};
document.getElementById('data').textContent=json;
document.getElementById('scale').value='1';
vm.runInNewContext(script+`
(async()=>{
 await load(0,0);
 await el('prev').onclick();assert.equal(index,127);
 await el('next').onclick();assert.equal(index,0);
 for(const k of ['a','b','d'])el(k).onclick();
 el('scale').value='20';el('scale').onchange();
 for(let i=1;i<=5;i++){await load(i,0);for(const k of ['full','bars','edge'])el(k).onclick()}
 await load(0,60);
 assert.equal(index,60);
})()`,{document,assert,atob,Blob,DecompressionStream,Response}).then(()=>{
 assert.equal(plots,140);assert.equal(draws,120);console.log('All pairs and chart frames decoded. Verified',plots,'panels and',draws,'chart crops.')
}).catch(e=>{console.error(e);process.exitCode=1});
