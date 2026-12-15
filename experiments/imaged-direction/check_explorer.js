const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const content=fs.readFileSync('results/explore.html','utf8');
const json=content.split('id="data" type="application/json">')[1].split('</script>')[0];
const script=content.split('<script>')[1].split('</script>')[0];
const ctl={};let draws=0;
function elem(){
 const ctx={createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData(img){draws++;assert(img.data[3]===255)},
 clearRect(){},arc(){},beginPath(){},moveTo(){},lineTo(){},stroke(){},fill(){}};
 return {width:24,height:24,getContext:()=>ctx,style:{setProperty(){}},append(){},appendChild(){},setAttribute(){}};
}
const document={getElementById:id=>ctl[id]??=elem(),createElement:elem};
document.getElementById('data').textContent=json;
vm.runInNewContext(script+`
for (const i of [0,49,96]){el('index').oninput({target:{value:i+1}}); for(const j of ['a','b','d'])el(j).onclick()}
el('next').onclick();assert.equal(idx,0);el('prev').onclick();assert.equal(idx,96);el('reset').onclick();assert.equal(idx,data.idx);
assert.equal(data.frames.length,97);assert.equal(mode,2);assert.equal(cards.length,5);
for(const q of data.models){assert.equal(q.length,2);assert.equal(q[0].length,2304)}
for(const v of data.frames){assert.equal(v.length,576)}
`,{document,assert});
assert.equal(draws,6*(1+3*(1+3)+3));console.log('Verified',draws,'draws and viewer controls.');
