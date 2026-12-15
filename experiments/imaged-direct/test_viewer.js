const fs=require('fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync('../One-pass-viewer.html','utf8');
const script=html.split('<script>')[1].split('</script>')[0];
let draws=0;
function element(ds){
 return {dataset:ds,style:{},value:'linear',setAttribute(k,v){this[k]=v},getBoundingClientRect(){return {width:240,height:325,left:0,top:0}},
 getContext(){
  return {createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)}},putImageData(z){assert([144*144,576*576,240*325,960*1300].includes(z.data.length/4));assert(z.data[3]===255)},
   drawImage(src,x,y,w,h){assert(x>=0&&y>=0&&x+w<src.width+1e-6&&y+h<src.height+1e-6);draws++}}
 }}}
const items={},canvases=Array.from({length:5},()=>element()),fields=['j','s'].map(field=>element({field})),views=['full','square','bars'].map(view=>element({view}));
const document={querySelectorAll(q){return q==='canvas'?canvases:q.includes('field')?fields:views},getElementById(k){return items[k]??=element()},createElement(){return element()}};
const context=vm.createContext({document,atob,window:{addEventListener(){}}});
items.updates=element();items.updates.value='1000';
vm.runInContext(script,context);
for(const f of fields){
 f.onclick();assert.equal(f['aria-pressed'],'true');
 let real=f.dataset.field==='j';
 assert.equal(items.truth.hidden,real);
 assert.equal(items.updates.disabled,!real);
 for(const step of real?['1000','200']:['1000']){
  items.updates.value=step;items.updates.onchange();
  for(const mode of ['linear','sqrt']){
   items.range.value=mode;items.range.onchange();
   for(const v of views){
    let before=draws;
    v.onclick();assert.equal(v['aria-pressed'],'true');
    assert.equal(draws-before,real?4:5);
    for(const c of canvases.slice(real?1:0))c.onclick({clientX:0,clientY:325});
   }
  }
 }
}
fields[0].onclick();assert.equal(items.length.textContent,'10 µm');
console.log('Checked both charts, zoom, intensity ranges, solver controls and click bounds.',draws,'draw calls.');
