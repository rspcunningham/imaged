const fs=require('fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync('../Attention-viewer.html','utf8');
const code=html.split('<script>')[1].split('</script>')[0];
let draws=0;
const buttons=[],views=['full','bars','edge','shift'].map(v=>element({v})),fields=['july','syn'].map(s=>element({s}));
const items={},canvases=[],listeners={};
function element(dataset={}){return {dataset,hidden:false,value:'lin',style:{},children:{},
 querySelector(s){return this.children[s]??=element()},setAttribute(k,v){this[k]=v},
 getBoundingClientRect(){return {left:0,top:0,width:240,height:325}},appendChild(b){buttons.push(b)},
 getContext(){
   return {createImageData(w,h){return {data:new Uint8ClampedArray(4*w*h)}},putImageData(px){assert.equal(px.data[3],255)},
   drawImage(src,...p){assert(p.length===2||p.length===8);if(p.length===8){let [x,y,w,h]=p;assert(x>=0&&y>=0&&x+w<=src.width+.00001&&y+h<=src.height+.00001)}
   draws++}}
 }}}
for(const k of ['ref','base','wide','slide','both','pixel','cnn']){items[k]=element();canvases.push(items[k].querySelector('canvas'))}
const document={body:{},getElementById(k){return items[k]??=element()},createElement(){return element()},
 querySelectorAll(s){return s==='canvas'?canvases:s==='[data-s]'?fields:views},addEventListener(k,cb){listeners[k]=cb}};
vm.runInNewContext(code,{atob,document});
assert.equal(buttons.length,64);
for(const b of fields){
 b.onclick();
 for(const v of views){
  v.onclick();
  assert.equal(v['aria-pressed'],'true');
  assert.equal(items.cnn.hidden,v.dataset.v!=='shift');
  if(v.dataset.v==='shift'){
   for(const t of buttons){t.onclick();assert.equal(t['aria-pressed'],'true')}
   items.reset.onclick();let score=items.base.children.output.textContent;
   listeners.keydown({key:'ArrowRight',target:{},preventDefault(){}});assert.equal(buttons[1]['aria-pressed'],'true');
   assert.notEqual(items.base.children.output.textContent,score);
   items.down.onclick();items.two.onclick();
  }else canvases[1].onclick({clientX:0,clientY:325});
  items.mode.value='hi';items.mode.onchange();
  items.mode.value='lin';items.mode.onchange();
 }
}
console.log('All chart modes, grid shifts, arrow keys and crop bounds passed.',draws,'draws');
