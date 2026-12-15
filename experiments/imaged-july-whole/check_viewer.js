const fs=require('fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync('../July-chart-viewer.html','utf8');
const script=html.split('<script>')[1].split('</script>')[0];
let draws=0;
function element(ds){
 return {dataset:ds,style:{},value:'linear',setAttribute(k,v){this[k]=v},getBoundingClientRect(){return {width:240,height:325,left:0,top:0}},
 getContext(){
  return {createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)}},putImageData(z){assert(z.data.length>=240*325*4);assert(z.data[3]===255)},
   drawImage(src,x,y,w,h){assert(x>=0&&y>=0&&x+w<src.width+1e-6&&y+h<src.height+1e-6);draws++}}
 }}}
const items={},canvases=Array.from({length:4},()=>element()),steps=[200,500,1000].map(s=>element({step:String(s)})),views=['full','square','eight','nine'].map(v=>element({view:v}));
const document={querySelectorAll(q){return q==='canvas'?canvases:q.includes('step')?steps:views},getElementById(k){return items[k]??=element()},createElement(){return element()}};
const context=vm.createContext({document,atob,window:{addEventListener(){}}});
vm.runInContext(script,context);
for(const s of steps){
 s.onclick(); assert.equal(s['aria-pressed'],'true');
 for(const v of views){
 v.onclick();assert.equal(v['aria-pressed'],'true');
 for(const c of canvases)c.onclick({clientX:0,clientY:325});
 }
}
items.range.value='sqrt';items.range.onchange();views[0].onclick();
assert.equal(items.length.textContent,'10 µm');assert.equal(draws,264);
console.log('Viewer data decoded. Verified all preset selections, ranges and click bounds.',draws,'draw calls.');
