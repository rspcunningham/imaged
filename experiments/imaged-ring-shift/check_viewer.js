/* Run with Node. Exercise all 60 control combinations without network or browser access. */
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('viewer.html','utf8');
const script=html.split('<script>')[1].split('</script>')[0];
const entries={};
const initial={position:'2',steps:'1000',edit:'fitted',compare:'free'};
const document={getElementById(id){
  return entries[id]??={value:initial[id],addEventListener(name,fn){this.run=fn}};
}};
vm.runInNewContext(script,{document});
let count=0;
for(const p of [0,1,2,3,4])for(const n of [200,1000])for(const e of ['fitted','zero83','restore83'])for(const c of ['free','truth']){
  entries.position.value=String(p);entries.steps.value=String(n);entries.edit.value=e;entries.compare.value=c;entries.edit.run();
  let out=entries.plots.innerHTML;
  assert((out.match(/<article>/g)||[]).length===2);
  assert((out.match(/data:image\/png;base64,iVBOR/g)||[]).length===2);
  assert(!out.includes('undefined'));
  assert(out.includes('Known gains') && out.includes(c==='free'?'Learned gains':'Ground truth'));
  assert((out.match(/<svg/g)||[]).length===2); count++;
}
console.log('Checked '+count+' pairs');
