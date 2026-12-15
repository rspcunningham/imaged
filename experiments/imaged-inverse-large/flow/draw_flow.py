"""Generate a vector computation graph with numerical heat maps from trace_inverse.py."""
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
D=Path(__file__).resolve().parent
data=np.load(D/'chart_components.npz')
W=1160
ink='#132f46'; body='#182a37'; grey='#526575'; edge='#919da3'; navy='#123951'
blue='#38769d'; pale='#eff6fb'; rule='#d7e0e6'
def text(x,y,s,size=20,c=body,b=False,align='middle',kind='sans'):
    font='Liberation Sans,Arial,sans-serif' if kind=='sans' else "Liberation Serif,Times New Roman,serif"
    wt='bold' if b else 'normal'
    sty='italic' if kind=='math' else 'normal'
    E.append(f'<text x="{x}" y="{y}" fill="{c}" font-family="{font}" font-size="{size}" font-style="{sty}" font-weight="{wt}" text-anchor="{align}">{escape(s)}</text>')
def wire(points,dashed=False,arrow=True):
    c=navy if dashed else edge
    prop='stroke-dasharray="6 5" ' if dashed else ''
    if arrow:prop+='marker-end="url(#'+('back' if dashed else 'to')+')"'
    E.append(f'<path d="M{points}" fill="none" stroke="{c}" stroke-linejoin="round" stroke-width="2.2" {prop}/>')
def node(x,y,w,title,sub='',highlight=False,h=68,ss=18,sz=20):
    c=blue if highlight else edge
    E.append(f'<rect x="{x}" y="{y-h/2}" rx="10" width="{w}" height="{h}" stroke="{c}" stroke-width="{2.4 if highlight else 1.8}" fill="{pale if highlight else "#ffffff"}"/>')
    text(x+w/2,y-4 if sub else y+6,title,sz,ink if highlight else body,highlight)
    if sub:text(x+w/2,y+21,sub,ss,blue if highlight else grey)
def head(num,y,caption,note):
    text(26,y,num,25,blue,True,'start')
    text(69,y,caption,26,ink,True,'start')
    text(1133,y-1,note,18,grey,False,'end')
def dot(x,y):
    E.append(f'<circle cx="{x}" cy="{y}" r="4.3" fill="{edge}"/>')
def div(y):E.append(f'<path d="M26 {y} H1134" stroke="{rule}" stroke-width="1.5"/>')
def pair(cx,y,key):
    # Each heat map is a numerical plot of 55 x 55 predicted amplitude samples.
    for k in range(2):
        dat=data[key][k]
        if key=='adjustment':
            # blue negative, orange positive
            t=np.clip(abs(dat)[...,None]/1.05,0,1)
            col=np.where((dat>0)[...,None],[195,76,16],[9,68,123])
            levels=np.round(np.array([250,250,248])*(1-t)+col*t).astype('uint8')
            value=levels[:,:,0].astype('int32')*65536+levels[:,:,1].astype('int32')*256+levels[:,:,2]
        else:
            value=np.round(np.clip(dat/1.30,0,1)*255).astype('int32')*65793
        E.append(f'<g shape-rendering="crispEdges" transform="translate({cx-112+k*114} {y}) scale(2)">')
        for row in range(55):
            changes=np.r_[0,np.flatnonzero(value[row,1:]!=value[row,:-1])+1,55]
            for a,b in zip(changes[:-1],changes[1:]):
                E.append(f'<rect x="{a}" y="{row}" width="{b-a}" height="1" fill="#{value[row,a]:06x}"/>')
        E.append('</g>')
def training():
    head('01',42,'Train the network','2,048 synthetic scenes    /    10,000 updates')
    for a,b in [(191,222),(392,423),(559,590),(766,797),(944,975)]:wire(f'{a} 137 H{b-2}')
    wire('1055 103 V78 H678 V101',True)
    text(866,66,'AdamW updates the weights θ',18,navy)
    node(26,137,165,'Known object','amplitude + phase')
    node(222,137,170,'Simulator  f','fixed optics')
    node(423,137,136,'97 views','images y')
    node(590,137,176,'Network  g','115,552 parameters',True,ss=16.8)
    node(797,137,147,'Predicted','amplitude')
    node(975,137,159,'Image loss','squared error')
    wire('109 171 V209 H1055 V173')
    E.append('<rect x="443" y="190" width="277" height="32" fill="white"/>')
    text(581,215,'True amplitude of the object',19,grey)
def inside():
    head('02',282,'Reconstruct a new object','One pass through g    /    Weights fixed')
    wire('176 423 H199 V354 H222')
    wire('199 423 V491 H222')
    dot(199,423)
    node(26,423,150,'97 images','144 × 144 each')
    node(224,354,161,'Center view','one image')
    wire('385 354 H421')
    node(423,354,199,'Subtract background','take square root',sz=18.3)
    wire('622 354 H658')
    node(660,354,192,'Enlarge 4×','repeat each pixel')
    wire('852 354 H912 V397')
    text(565,418,'Coarse amplitude',18,grey)
    node(224,491,146,'All views','√(y + 0.01)')
    wire('370 491 H393')
    node(395,491,136,'Mix views','97 → 48',True)
    wire('531 491 H554')
    node(556,491,150,'Local filters','5 layers',True)
    wire('706 491 H729')
    node(731,491,150,'16 values','per pixel',True)
    text(297,550,'Normalize per view',16.5,grey)
    text(463,550,'1 × 1 filters',16.5,grey)
    text(631,550,'3 × 3 filters',16.5,grey)
    text(806,550,'3 × 3 filters',16.5,grey)
    wire('881 491 H912 V449')
    E.append(f'<circle cx="912" cy="423" r="24" fill="white" stroke="{navy}" stroke-width="2.3"/>')
    text(912,433,'+',33,navy)
    wire('936 423 H968')
    node(970,423,164,'Amplitude','576 × 576')
    text(1052,484,'Clip to [0, 1]',17.5,grey)
    text(565,442,'Learned correction',18,blue)
    text(581,590,'Arrange the 16 values into a 4 × 4 block, multiply by 0.12 and add to the coarse amplitude.',19,ink)
def example():
    div(616)
    for cx,key,label in [(148,'base','Coarse amplitude'),(434,'adjustment','Learned correction'),(720,'result','Network output'),(1010,'reference','True amplitude')]:
        text(cx,653,label,20,blue if key=='adjustment' else ink,True)
        pair(cx,674,key)
    text(291,739,'+',32,ink)
    wire('564 729 H590')
    E.append(f'<path d="M865 653 V790" stroke="{rule}" stroke-width="2"/>')
    text(580,821,'Finest bars on the test chart. Blue darkens a pixel and orange brightens it. The three gray plots use the same scale.',18,grey)
def refinement():
    head('03',892,'Optional fit to the measurements','1,000 updates    /    Known simulated phase')
    for a,b in [(207,255),(446,494),(674,722),(903,951)]:wire(f'{a} 987 H{b-2}')
    wire('1042 953 V930 H350 V951',True)
    text(697,921,'Gradient descent updates this image only',18,navy)
    node(26,987,181,'Network output','starting image')
    node(255,987,191,'Current image','amplitude',True)
    node(494,987,180,'Simulator  f','fixed optics')
    node(722,987,181,'Predicted','97 views')
    node(951,987,183,'Camera loss','squared error')
    node(694,1071,209,'97 input images',h=48)
    wire('903 1071 H1042 V1023')
    text(26,1077,'Compare camera images in square-root units.',18,grey,False,'start')
def svg(name,top,bottom,parts):
    global E
    E=[]
    for f in parts:f()
    start=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{bottom-top}" viewBox="0 {top} {W} {bottom-top}"><title>Learned inverse of the synthetic microscope</title><defs>'
    for k,c in [('back',navy),('to',edge)]:
        start+=f'<marker id="{k}" markerWidth="6" markerHeight="6" refX="5.5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="{c}"/></marker>'
    start+=f'</defs><rect x="0" y="{top}" width="1160" height="{bottom-top}" fill="white"/>'
    (D/(name+'.svg')).write_text(start+'\n'.join(E)+'</svg>')
svg('inverse-flow',0,1120,[training,lambda:div(239),inside,example,lambda:div(849),refinement])
svg('inside-g',241,849,[inside,example])
