from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pathlib import Path
import fitz,os,math
W,H=960,658
path=str(Path(__file__).resolve().with_name('Imaged-tokenization-review.pdf'))
for fn,ext in [('R','Regular'),('S','Semibold'),('B','Bold'),('H','ExtraBold')]:
 fm.registerFont(TTFont(fn,'/usr/share/fonts/truetype/open-sans/OpenSans-'+ext+'.ttf'))
fm.registerFont(TTFont('M','/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'))
fm.registerFont(TTFont('D','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
c=canvas.Canvas(path,pagesize=(W,H),pageCompression=1)
c.setTitle('Which measurements should attend to each other? | ImAGeD')
c.setAuthor('ImAGeD  /  Research notes')
ink='#122C40';text='#253F53';soft='#496577';rule='#D6E1E7';blue='#27579A';rust='#9C4317';teal='#006F65';bg='#F1F6F7';gold='#D98B16';white='#FFFFFF'
tones=[blue,rust,teal]
base='https://github.com/rspcunningham/imaged/blob/0b55d50efe77dc9305859765542d88b9f54865b3/experiments/'
def box(x,y,w,h,fill,r=0):
 c.setFillColor(HexColor(fill))
 c.roundRect(x,H-y-h,w,h,r,stroke=0,fill=1)
def line(x,y,x2,y2,color=rule,lw=.8):
 c.setLineWidth(lw);c.setStrokeColor(HexColor(color));c.line(x,H-y,x2,H-y2)
def label(x,y,t,size=12,font='R',color=ink,align='left',url=None,maxw=None):
 t=str(t);w=fm.stringWidth(t,font,size)
 if maxw and w>maxw+.4:print('TOO WIDE',maxw,round(w,1),t[:70])
 if align=='center':x-=w/2
 if align=='right':x-=w
 if x+w>W-12: print('MARGIN',t[:60],x+w)
 c.setFont(font,size);c.setFillColor(HexColor(color));c.drawString(x,H-y-size,t)
 if url:
  c.linkURL(url,(x,H-y-size-3,x+w,H-y+2),relative=0,thickness=0)
  line(x,y+size+2,x+w,y+size+2,color,.45)
def para(x,y,w,t,s=12,l=17,color=text,font='R',limit=0):
 buf='';lines=[]
 for word in t.split():
  test=(buf+' '+word).strip()
  if fm.stringWidth(test,font,s)>w:
   lines.append(buf);buf=word
  else:buf=test
 if buf: lines.append(buf)
 for i,a in enumerate(lines):label(x,y+i*l,a,s,font,color)
 if limit and len(lines)>limit: print('WRAP',len(lines),limit,t[:64])
 return y+len(lines)*l
def page(n,tag,title,sub):
 label(34,20,'IMAGED     /     FOURIER PTYCHOGRAPHY',10,'B',teal)
 label(926,20,tag.upper(),10,'B',soft,'right')
 line(34,42,926,42)
 label(34,53,title,26,'B',ink,maxw=890)
 label(34,98,sub,12.6,'R',soft,maxw=890)
 line(34,618,926,618)
 label(34,630,'Research note     /     15 December 2026',9.5,'S',soft)
 label(480,630,'Experimental branch',9.5,'S',teal,'center',base+'SESSION.md')
 label(926,630,str(n).zfill(2)+'    /    07',10,'B',soft,'right')
def sec(x,y,t,col=ink):label(x,y,t,15,'B',col)
def block(x,y,w,h,title,body,col=teal,fs=12,ls=17):
 box(x,y,w,h,bg,7);box(x,y,3,h,col)
 label(x+15,y+10,title,12.7,'B',col)
 para(x+15,y+33,w-29,body,fs,ls,limit=int((h-36)/ls)+1)
def chart():
 page(1,'01   /   Three layouts','What counts as one token?', 'Each square represents one reading. Across a row, the light stays fixed. Down a column, the camera pixel stays fixed.')
 designs=[('A','One pixel','129,600 tokens','97 readings','Mix the lights inside each token. Attention compares locations.','Which other pixels help recover the gap between two bars?'),
 ('B','One capture','97 tokens','129,600 readings','Summarize each image. Attention compares entire exposures.','Which lights are redundant, dim or unusual across the field?'),
 ('C','One pixel under one light','12,571,200 tokens','1 reading + context','Compare lights at a pixel, then share the result with nearby pixels.','Which lights help recover the gap at this particular location?')]
 for i,(key,name,count,dim,body,q) in enumerate(designs):
  x=34+i*302;col=tones[i]
  box(x,139,288,370,'#F3F7FA',8)
  box(x+16,155,23,23,col,5);label(x+27.5,158,key,11,'B',white,'center')
  label(x+48,155,name,14.8,'B',ink,maxw=236)
  label(x+168,194,'CAMERA PIXELS',9.3,'B',soft,'center')
  label(x+13,257,'LEDs',10.7,'S',soft)
  for l in range(5):
   for p in range(8):
    chosen=[p==3,l==2,(l==2 and p==3)][i]
    box(x+59+p*27.3,216+l*19.8,24.2,16.7,col if chosen else '#D5E1E8',1.7)
  label(x+16,331,count,16.3,'B',col)
  label(x+16,361,dim+' per token',11.6,'S',ink)
  para(x+16,388,256,body,11.5,16,limit=3)
  line(x+16,441,x+272,441)
  para(x+16,453,256,q,11.5,16,col,'S',limit=3)
 label(34,525,'Color marks the readings grouped into one token. The small grids stand in for the 360 × 360 July field and 97 exposures.',11.2,'R',soft)
 box(34,556,892,47,'#E0F1ED',7)
 label(46,569,'First test',12.6,'B',teal)
 label(128,569,'Use C to combine the lights at each pixel, then A to reconstruct the image from those combinations.',12,'S',ink,maxw=796)
 c.showPage()
chart()
page(2,'02   /   Fourier ptychography','What has already been done in FPM?', 'Camera frames, intermediate feature channels and lighting corrections are different things to put into attention.')
def finding(y,idx,title,where,body):
 label(34,y,idx,13,'B',teal);label(84,y,title,13.3,'B',ink,maxw=840)
 label(84,y+22,where,10.5,'S',soft)
 para(84,y+42,837,body,11.6,16.3,limit=3)
finding(133,'01','Zhao et al.   /   FP-transformer   /   2023','Spatial and feature attention   ·   Abstract and authors’ code archive, detailed on page 3',
 'The abstract describes an image sequence. The code first mixes 225 LED images into 512 features at each spatial location. Within local windows, attention compares pixels and groups of learned features. The model predicts phase and amplitude. The individual LEDs have already been mixed by the time attention runs.')
line(34,235,926,235)
finding(246,'02','Zhang et al.   /   Physics-based channel attention   /   2022 issue','Exposure and pupil calibration   ·   Abstract',
 'Channel attention corrects LED intensity variation and combines Zernike modes for pupil recovery. This directly motivates a global capture branch for nuisance estimation. The experiment does not isolate a learned, spatially varying choice of which light to use at each pixel.')
line(34,345,926,345)
finding(356,'03','Wang et al.   /   Residual local mixture network   /   2024','Spatial attention and channel weighting   ·   Full text, Figures 1–4 and Table 2',
 'After feature extraction, the network combines spatial pooling within channels with spatial attention. It also studies a Gaussian diffusion component. Its table compares these modules and their combination. The channels after a convolution may already mix multiple LEDs, so those scores cannot answer whether preserving LED identity helps.')
line(34,456,926,456)
finding(467,'04','Pham et al.   /   Phys-trans FPM   /   2025','Reflective imaging   ·   Abstract',
 'This work combines physical priors and a transformer to reconstruct reflective FPM data. It reports results on circuit inspection. It strengthens the case for comparing against established FPM transformers, while leaving our specific token comparison open.')
label(34,582,'Paper implication',11.8,'B',teal)
label(161,582,'A stronger claim would connect a design choice to measurement-supported detail and fewer false edges.',11.3,'S',ink,maxw=762)
c.showPage()
page(3,'03   /   Zhao et al.   •   Source code','Where the microscope enters FP-transformer','The released model receives only images. Its training examples and target images both depend on the simulated microscope.')
stages=[
 ('225 exposures','128 × 128 each','Fixed order, one input channel per LED.'),
 ('Mix all lights','512 features','3 × 3 and 1 × 1 convolutions combine the exposures.'),
 ('Attend locally','12 blocks','Compare pixels and groups of 16 features in 16 × 16 windows.'),
 ('Two images','512 × 512 each','Two 2× stages produce normalized phase and amplitude.')]
for i,(title,shape,explain) in enumerate(stages):
 x=34+228*i
 box(x,136,208,116,'#E0F1ED' if i==1 else bg,6)
 label(x+12,147,title,13.7,'B',teal if i==1 else ink)
 label(x+12,171,shape,12,'B',soft)
 para(x+12,195,184,explain,11,15,limit=3)
 if i<3:label(x+218,182,'→',16,'D',soft,'center')
sec(34,269,'What stays fixed in the released simulator?')
for i,(term,explain) in enumerate([
 ('Illumination','15 × 15 square grid, 2 mm spacing, 60 mm above the sample. Each position sets a shift in frequency space.'),
 ('Optics','625 nm light, 4× magnification, numerical aperture 0.16, ideal circular opening and 4.4 µm camera pixels.'),
 ('Training labels','The code takes the union of frequencies seen under any LED, softens its boundary and filters both targets.'),
 ('Test split','The defaults use 100 DIV2K pairs for training and 50 Urban100 pairs for testing under the same optics.')]):
 y=300+i*32
 if not i%2:box(34,y,892,32,bg,2)
 label(46,y+7,term,11.6,'B',ink)
 label(182,y+7,explain,11.45,'R',text,maxw=734)
block(34,442,436,104,'What can change at inference?', 'The code pads images to multiples of 16 and assumes a square grid. Other square sizes may work. The first layer requires 225 channels, and swapping LEDs changes which weights process them.',blue,11.05,15.5)
block(489,442,437,104,'What remains unproven?', 'The abstract reports real images. I could not verify the paper’s hardware settings. The released simulator is dated after publication. Testing new scenes leaves transfer across microscopes open.',rust,11.05,15.5)
label(34,559,'Authors’ code archive',10.6,'B',teal,url='https://drive.google.com/file/d/12fcCAAZO80QHaEUhFHB5mzVU64eTu5A1/view?usp=drive_link')
label(168,559,'simulation.py 64–97, 112–215     /     main_train.py 50–94, 189–196, 312–340     /     SSIMloss.py 60–73',10.4,'S',soft)
label(34,581,'FP_T.py 77–86, 146–206, 434–443, 664–671, 753–785',10.4,'S',soft)
label(446,581,'Our simulation code',10.4,'B',teal,url=base+'imaged-inverse/model.py')
label(611,581,'Our target generation',10.4,'B',teal,url=base+'imaged-inverse-large/build.py')
c.showPage()
page(4,'04   /   Evidence across fields','The strongest evidence for using both axes', 'These studies test related computations. Their image-formation models and target quantities differ from Fourier ptychography.')
sec(34,135,'Light-field super-resolution   /   Liang et al. [5]')
para(34,163,886,'A transformer exchanges information among angular views at each location. A second transformer works spatially within each view. The authors tested both pieces separately at 4× super-resolution. The numbers below are PSNR in dB, where higher is better.',11.8,16.6,limit=2)
rows=[('Attention layout','Parameters','EPFL','HCIold','INRIA'),('Angular + angle position','1.42M','28.98','37.38','30.93'),('Spatial + pixel position','1.28M','28.95','37.41','30.98'),('Both with position','1.16M','29.25','37.46','31.20')]
for i,r in enumerate(rows):
 y=211+i*32
 if i in [0,3]:box(34,y,892,32,ink if i==0 else '#DFF2ED',3)
 for j,v in enumerate(r):
  label([48,491,630,775,907][j],y+7,v,11.5,'B' if i in [0,3] else 'R',white if i==0 else teal if i==3 else text,'left' if j==0 else 'right')
 if i==1:line(34,y+32,926,y+32)
label(34,349,'Table III, variants 3, 5 and 6. Gains over the better single-axis model were 0.27, 0.05 and 0.22 dB. Parameter counts differ.',10.8,'S',soft)
sec(34,384,'Photometric stereo   /   Ikehata [6, 7]')
para(34,410,886,'PS-Transformer combines per-light intensities with features extracted from local image neighborhoods. Its two branches together beat either alone on the reported DiLiGenT ablation. It uses known light directions. SDM-UniPS later pooled features over lights at each position and then mixed sampled positions without requiring those calibrated directions.',11.8,16.6,limit=3)
block(34,482,437,119,'How much spatial context helps?', 'In SDM-UniPS Table 1, error under mixed lighting fell from 11.8° for local prediction to 8.0° with 2,048 sampled locations. Using 20,480 left it at 8.0°. These are surface-normal errors.',teal,11.4,15.6)
block(489,482,437,119,'What might transfer to our data?', 'A local patch can reveal a fringe whose meaning is ambiguous in a single reading. Attention over lights can then select useful patterns. The measured gains above do not predict July performance.',blue,11.4,15.6)
c.showPage()
page(5,'05   /   Proposed experiment','Let the useful lights change with location', 'The discriminating test is whether one set of weights per field is enough. The proposed variants keep a dense path from every pixel.')
steps=[('01','Local features','Apply the same small encoder to every capture. Retain the raw center reading and add a learned LED identity.'),('02','Four queries','At each position, let four queries read all 97 light features. Each returns 24 values. Keep the 96 outputs and center LED as a 97-wide input.'),('03','Spatial reconstruction','Use the same two sliding blocks as the per-pixel model. Predict the 4 × 4 output patch with the usual center-image skip.')]
for i,(n,t,b) in enumerate(steps):
 x=34+i*302;box(x,137,288,140,bg,6)
 label(x+14,150,n,11,'B',teal);label(x+43,147,t,13.5,'B',ink,maxw=243)
 para(x+14,177,260,b,11.3,15.6,limit=6)
sec(34,298,'Three ways to calculate the mixing weights')
for i,(a,b) in enumerate([('Fixed','Learn one mix per query across LEDs. Keep it constant across scenes and positions.'),('Per capture set','Pool each exposure across the input field. Share the resulting weights over all locations.'),('Per pixel','Compute the weights from the local features of each light at each position.')]):
 y=331+i*32;label(34,y,a,11.7,'B',tones[i]);label(167,y,b,11.5,'R',text,maxw=754)
line(34,430,926,430)
para(34,443,890,'Keep the value features, spatial decoder, loss, training crops and LED order matched. Report parameter counts and memory. The per-capture arm is a controlled global weighting test. A full 97-token self-attention encoder is a separate, more expressive variant.',11.4,16.2,limit=2)
block(34,495,438,109,'Check that the bars are real','Delete the middle stripe, regenerate every exposure and check whether the output changes correctly. Score both orientations, plain edges and genuine bright rims.',teal,11.1,15.5)
block(489,495,437,109,'Check where location matters','Move a simulated illumination defect across the field. Test the affected and unaffected regions separately. Record July shift sensitivity and stripe strength as distinct outcomes.',rust,11.1,15.5)
c.showPage()
page(6,'06   /   Computational tradeoffs','Why keep the two axes separate?', 'July has P = 360 × 360 = 129,600 camera pixels and L = 97 lights. A score counts one query–key pair, per head and layer.')
counts=[
('Operation','Scores','July field'),
('Compare 97 whole-image summaries','L²','9,409'),
('Local spatial attention per pixel, 7 × 7','49P','6,350,400'),
('Four queries read all lights at each pixel','4LP','50,284,800'),
('All lights compare at each pixel','L²P','1,219,406,400'),
('Global spatial attention on pixel tokens','P²','16,796,160,000'),
('Global attention on every pixel–light pair','(LP)²','158,035,069,440,000')]
for i,r in enumerate(counts):
 y=137+32*i
 if i==0 or i%2==0 or i==3:box(34,y,892,32,ink if not i else '#E0F1ED' if i==3 else bg,2)
 for j,v in enumerate(r):
  label([48,594,905][j],y+7,v,11.6,'B' if not i or i==3 else 'R' if j==0 else 'M',white if not i else teal if i==3 else text,'left' if j==0 else 'right')
para(34,373,887,'These counts cover attention scores only. Runtime also depends on feature width, encoding, memory traffic, chunking and device support. The four-query option must still run its spatial decoder. A factorized model avoids constructing the huge joint score matrix.',11.5,16.1,limit=2)
sec(34,427,'Preserve detail when a whole image becomes a token')
para(34,454,885,'Compressing a whole exposure to a small vector risks losing fine bars. Keep a feature map for each capture. Use its summary for attention, then apply the resulting 97 × 97 mixing matrix to the full maps. Every pixel keeps its own values. Restormer [8] and MST [9] use related channel or spectral mixing. Whether shared LED weights suffice here remains open.',11.5,16.3,limit=4)
block(34,535,892,70,'Avoid imposing a fake order on the LEDs','The third axis indexes lights, and consecutive indices need not be equally spaced. Start with a learned LED ID, or encode ring and azimuth if the layout is available. Keep the identity paired with its reading when shuffling. Use 2D RoPE for spatial positions.',teal,11,15.6)
c.showPage()
page(7,'07   /   Linked reading list','Sources and evidence limits', 'Click a title to open the source. Items 1–4 are direct FPM work. The others support design choices in related tasks.')
refs=[
('Zhao et al.','Transformer-Based Reconstruction for Fourier Ptychographic Microscopy','IEEE Access, 2023 · Abstract + code','https://doi.org/10.1109/ACCESS.2023.3309878'),
('Zhang et al.','Physics-based learning with channel attention for Fourier ptychographic microscopy','J. Biophotonics, 2022 · Abstract','https://doi.org/10.1002/jbio.202100296'),
('Wang et al.','Fourier Ptychographic Microscopy Reconstruction Method Based on Residual Local Mixture Network','Sensors, 2024 · Figs. 1–4','https://pmc.ncbi.nlm.nih.gov/articles/PMC11243804/'),
('Pham et al.','Phys-trans FPM, reflective Fourier ptychography for circuit inspection','Measurement, 2025 · Abstract','https://doi.org/10.1016/j.measurement.2025.118459'),
('Liang et al.','Light Field Image Super-Resolution With Transformers','IEEE SPL, 2022 · Table III','https://arxiv.org/abs/2108.07597'),
('Ikehata','PS-Transformer, sparse photometric stereo with self-attention','BMVC, 2021 · Figs. 1–2','https://arxiv.org/abs/2211.11386'),
('Ikehata','Scalable, Detailed and Mask-Free Universal Photometric Stereo','CVPR, 2023 · §3, Table 1','https://openaccess.thecvf.com/content/CVPR2023/html/Ikehata_Scalable_Detailed_and_Mask-Free_Universal_Photometric_Stereo_CVPR_2023_paper.html'),
('Zamir et al.','Restormer, efficient high-resolution image restoration','CVPR, 2022 · §3.1','https://arxiv.org/abs/2111.09881'),
('Cai et al.','Mask-guided Spectral-wise Transformer for Efficient Hyperspectral Image Reconstruction','CVPR, 2022 · Fig. 2, §3','https://openaccess.thecvf.com/content/CVPR2022/papers/Cai_Mask-Guided_Spectral-Wise_Transformer_for_Efficient_Hyperspectral_Image_Reconstruction_CVPR_2022_paper.pdf'),
('Lee et al.','Set Transformer, pooling observations with learned queries','ICML, 2019 · §3.2','https://proceedings.mlr.press/v97/lee19d.html'),
('Bertasius et al.','Is Space-Time Attention All You Need for Video Understanding?','ICML, 2021 · Table 1','https://arxiv.org/abs/2102.05095'),
('Kang et al.','Attentional ptycho-tomography for 3D X-ray imaging','Light Sci. Appl., 2023 · Fig. 7','https://doi.org/10.1038/s41377-023-01181-8')]
for i,(a,t,scope,url) in enumerate(refs):
 y=133+i*29
 label(34,y,str(i+1).zfill(2),10.2,'B',teal)
 label(61,y,a,10.3,'S',ink,maxw=101)
 label(167,y,t,10.2,'S',blue,url=url,maxw=555)
 label(926,y,scope,10,'R',soft,'right',maxw=199)
 line(34,y+21,926,y+21)
para(34,492,892,'This targeted review used Crossref, OpenAlex, Europe PMC and primary papers, including a citation search around FP-transformer. Search terms included Fourier ptychography, transformer, illumination, channel attention, spatial-angular attention and photometric stereo. Several follow-up searches were unavailable. Titles are shortened where needed.',10.7,15.2,limit=3)
para(34,550,892,'Set Transformer motivates learned pooling. TimeSformer separates space and time. Kang et al. separate reconstructed volume axes. Neither time nor depth is an LED index. No paper reviewed here establishes superiority under our exact July protocol.',10.7,15.2,limit=2)
for x,t,url in [(34,'July source analysis',base+'imaged-july-angular/README.md'),(218,'Previous architecture results',base+'imaged-window/overview.csv'),(462,'Our 2D RoPE code',base+'imaged-window/global_rope.py'),(657,'FP-transformer repository','https://github.com/zhaolin6/FPTransfomer')]:
 label(x,592,t,10.4,'B',teal,url=url)
c.showPage()
c.save()
doc=fitz.open(path)
for i,p in enumerate(doc):
 p.get_pixmap(matrix=fitz.Matrix(.86,.86)).save(f'check{i+1}.png')
 if i==2:
  p.get_pixmap(matrix=fitz.Matrix(1.55,1.55),clip=fitz.Rect(6,45,954,554)).save(str(Path(path).with_name('Imaged-Zhao-architecture.png')))
 if i==0:
  p.get_pixmap(matrix=fitz.Matrix(1.65,1.65),clip=fitz.Rect(6,45,954,612)).save(str(Path(path).with_name('Imaged-token-layouts.png')))
print(len(doc),len(doc[-1].get_links()),'pages, last page links')
