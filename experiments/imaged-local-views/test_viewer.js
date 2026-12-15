const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict'),zlib=require('node:zlib');
const doc=fs.readFileSync('out/compare.html','utf8');
const json=doc.split('id="data">')[1].split('</script>')[0];
const script=doc.split('<script>')[1].split('</script>')[0];
const controls={},data=JSON.parse(json);let count=0;
assert.equal(data.scenes.length,34);
for(const [i,scene] of data.scenes.entries()){
 assert.equal(scene.k.length,97);assert.equal(scene.scores.length,6);
 scene.frames.forEach((r,j)=>{assert.equal(zlib.inflateSync(Buffer.from(r||data.truth,'base64')).length,i?576**2:j?960*1300:240*325);});
}
function ctx(){return {
 drawImage(img,x,y,w,h,dx,dy,dw,dh){assert(x>=0&&y>=0&&x+w<=img.width+1e-4&&y+h<=img.height+1e-4);count++},
 createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)}},putImageData(a){assert(a.data[3]===255)},
 beginPath(){},lineTo(){},moveTo(){},arc(){},fill(){},stroke(){},clearRect(){}}}
function elem(){return {append(){},appendChild(){},style:{setProperty(){}},setAttribute(){},getContext:ctx,value:'auto'}}
const document={getElementById:id=>controls[id]??=elem(),createElement:elem};
document.getElementById('data').textContent=json;
const environment={Math,document,window:{addEventListener(){}},atob,Blob,DecompressionStream,Response,console};
vm.runInNewContext(script+ `
(async()=>{
for (const i of [0,1,2,14,26,33]){
 await load(i);
 for (const key of ['bars','edges','zoom','full'])el(key).onclick();
 if(!rasters.length) throw Error('missing');
}
})()`,environment).then(()=>{assert(count>=180);console.log('Verified all data and',count,'image draws.')}).catch(e=>{console.error(e);process.exitCode=1});
