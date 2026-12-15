const fs=require('node:fs'),vm=require('node:vm'),zlib=require('node:zlib'),assert=require('node:assert/strict');
const src=fs.readFileSync('results/Compare.html','utf8'),js=src.split('<script>')[1].split('</script>')[0];
const raw=src.split('id="data" type="application/json">')[1].split('</script>')[0],d=JSON.parse(raw);
assert.equal(d.charts.length,7);assert.equal(d.titles.length,7);
let verified=0,drawn=0;
function check(z){
  assert.equal(z.length,7);
  for(const [w,h,b] of z){const a=zlib.inflateSync(Buffer.from(b,'base64'));assert.equal(a.length,w*h);verified++}
}
for(const k of d.charts){check(k.frames);assert.equal(k.score.length,7);
 if(k.deletion)for(const dir of ['X','Y'])for(const cond of ['before','after'])check(k.deletion[dir][cond])}
assert.equal(verified,189);
const nodes={},ctx={createImageData(w,h){return {data:new Uint8ClampedArray(4*w*h)}},putImageData(v){assert.equal(v.data[3],255)},
 drawImage(o,x,y,w,h){assert(x>=0&&y>=0&&x+w<=o.width+.001&&y+h<=o.height+.001);drawn++}};
function make(){return {value:'0',setAttribute(){},style:{setProperty(){}},classList:{toggle(){}},append(){},appendChild(){},getContext(){return ctx}}}
const document={createElement:make,getElementById:k=>(nodes[k]??=make())};document.getElementById('data').textContent=raw;
vm.runInNewContext(js+`
(async()=>{
 for(let i=0;i<7;i++){
  await load(i,'full');assert.equal(page,i);
  for (const mode of ['bars','edge'])await el(mode).onclick();
  if(i>0&&i<6)for (const mode of ['X','Y'])await el(mode).onclick();
 }
 await load(0,'X');assert.equal(mode,'full');
 el('limits').value='1.7';el('limits').onchange();el('size').onclick();assert.equal(large,true);
})()`,{document,assert,Blob,Response,atob,DecompressionStream}).then(()=>{
 assert.equal(drawn,(7*3+6+5*4+2)*7);console.log('Verified',verified,'decoded frames and',drawn,'draw operations')
}).catch(e=>{console.error(e);process.exitCode=1})
