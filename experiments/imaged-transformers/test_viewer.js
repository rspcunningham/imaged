const fs=require('fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const script=fs.readFileSync('../FPM-comparison.html','utf8').split('<script>')[1].split('</script>')[0];
let draws=0;
function element(ds){
 return {dataset:ds,style:{},value:'default',setAttribute(k,v){this[k]=v},getBoundingClientRect(){return {width:240,height:325,left:0,top:0}},
 getContext(){
  return {createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)}},putImageData(z){assert(z.data.length>=240*325*4);assert(z.data[3]===255)},
   drawImage(src,x,y,w,h){assert(x>=0&&y>=0&&x+w<src.width+1e-6&&y+h<src.height+1e-6);draws++}}
 }}}
const items={step:{value:'8'}},canvases=Array.from({length:4},()=>element()),sets=['s','j'].map(s=>element({case:s})),views=['full','edge','bars'].map(v=>element({view:v}));
const document={querySelectorAll(q){return q==='canvas'?canvases:q.includes('case')?sets:views},getElementById(k){return items[k]??=element()},createElement(){return element()}};
const context=vm.createContext({document,atob,window:{addEventListener(){}}});
vm.runInContext(script,context);
for(const s of sets){
 s.onclick();assert.equal(s['aria-pressed'],'true');
 for(const r of ['wide','default']){
   items.mode.value=r;items.mode.onchange();
   for(let i=0;i<=8;i++){
     items.step.value=String(i);items.step.oninput();
     for(const k of ['iter','cold','cnn'])assert(items[k].textContent.includes('Rim'));
   }
   for(const v of views){
     v.onclick();assert.equal(v['aria-pressed'],'true');
     for(const c of canvases)c.onclick({clientX:0,clientY:325});
   }
 }
}
views[0].onclick();assert.equal(items.length.textContent,'10 µm');
console.log('Verified the image data, modes, zoom and steps.',draws,'draw calls.');
