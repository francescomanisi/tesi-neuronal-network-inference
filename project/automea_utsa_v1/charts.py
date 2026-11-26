"""Portable SVG + PNG; no scientific image generation or opaque smoothing."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np
from plots_base import begin,envelope,line,text,save

def png(svg):
    from PIL import Image,ImageDraw,ImageFont
    doc=ET.parse(svg).getroot()
    im=Image.new('RGB',(int(doc.attrib['width']),int(doc.attrib['height'])),'white')
    draw=ImageDraw.Draw(im)
    for n in doc.iter():
        tag=n.tag.split('}')[-1]
        if tag=='path':
            coords=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',n.attrib['d'])))
            draw.line(coords,fill=n.attrib['stroke'])
        elif tag=='text':
            size=int(float(n.attrib.get('font-size',14)))
            try:font=ImageFont.truetype('DejaVuSans.ttf',size)
            except OSError:
                try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)
                except OSError:font=ImageFont.load_default()
            draw.text((float(n.attrib['x']),float(n.attrib['y'])),n.text or '',font=font,fill='#222',anchor='ls')
    im.save(Path(svg).with_suffix('.png'))

def panel(path,t,rate,trains,start,end,title,methods=None):
    methods=methods or {}
    height=710+len(methods)*42
    parts=begin(title,height)
    parts.append(text(30,50,'Rate originale e spike SpiQ. Scale locali. Intervalli AutoMEA diversi dalle durate AutoMIND.',12))
    p,xf=envelope(t,rate,start,end,80,180);parts+=p
    parts.append(text(15,340,'Raster SPK',13))
    for ch,train in enumerate(trains):
        a,b=np.searchsorted(train,[start,end]);y=320+(ch+.5)/max(1,len(trains))*260
        parts.extend(line(xf(s),y-1.5,xf(s),y+1.5,'#333') for s in train[a:b])
    parts.append(text(15,365,str(len(trains))+' canali',12))
    colors=['#555','#186ab4','#258036','#aa3344','#9b5900','#8844aa','#00838f','#111']
    for k,(name,events) in enumerate(methods.items()):
        y=640+k*42;c=colors[k%len(colors)]
        parts.extend([text(10,y,name,10),line(210,y,1230,y,'#ccc')])
        visible=0
        for e in events:
            a=e['start_s'];b=e.get('end_s')
            if b is None:continue
            if a<end and b>=start:
                visible+=1
                parts.extend([line(xf(max(start,a)),y-4,xf(min(end,b)),y-4,c),line(xf(max(start,a)),y-8,xf(max(start,a)),y+3,c)])
        parts.append(text(150,y+14,'n='+str(visible),10))
    parts.append(text(30,height-20,'Tempi assoluti (s); n = intervalli che intersecano la finestra, inclusi bordi.',12))
    svg=Path(str(path)+'.svg');save(svg,parts);png(svg)

def overview(path,t,rate,methods,name):
    end=float(t[-1]+np.median(np.diff(t)))
    panel(path,t,rate,[],0,end,name,methods)
