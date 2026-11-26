"""Static scientific SVG: min/max envelope preserves narrow spikes on overview."""
from html import escape
from pathlib import Path
import numpy as np

METHODS = ['global_official','global_r05','global_r02','local_official','local_r05','local_r02']
COLORS = ['#111111','#1565c0','#c62828','#555555','#00838f','#ad1457']


def text(x,y,value,size=14):
    return '<text x="%g" y="%g" font-size="%g">%s</text>' % (x,y,size,escape(str(value)))


def line(x1,y1,x2,y2,color='#888'):
    return '<path d="M %.2f %.2f L %.2f %.2f" stroke="%s" fill="none"/>' % (x1,y1,x2,y2,color)


def begin(title,height):
    return ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="%d" viewBox="0 0 1280 %d">' % (height,height),
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Arial, sans-serif" fill="#222">',text(30,28,title,13)]


def save(path,parts):
    Path(path).write_text('\n'.join(parts+['</g></svg>'])+'\n',encoding='utf-8',newline='\n')


def envelope(t,y,start,end,top=70,height=240):
    parts=[]
    mask=(t>=start)&(t<end)
    tx, yy=t[mask],y[mask]
    ymax=max(float(yy.max()) if len(yy) else 0,1e-9)
    ymin=min(0,float(yy.min()) if len(yy) else 0)
    xf=lambda z: 210+(z-start)/(end-start)*1020
    yf=lambda v: top+height-(v-ymin)/(ymax-ymin)*height
    edges=np.linspace(start,end,1021)
    bounds=np.searchsorted(tx,edges)
    for i,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
        if b>a:
            parts.append(line(210+i,yf(yy[a:b].min()),210+i,yf(yy[a:b].max()),'#555'))
    parts += [line(210,top+height,1230,top+height),text(15,top+20,'Rate AutoMIND'),
              text(15,top+42,'scala locale',12),text(150,top+12,'%.3g'%ymax,12),
              text(150,top+height,'%.3g'%ymin,12)]
    for v in np.linspace(start,end,6):
        parts += [line(xf(v),top+height,xf(v),top+height+5), text(xf(v)-15,top+height+23,'%.1f'%v,12)]
    return parts,xf


def lanes(events,start,end,top):
    parts=[]
    xf=lambda v:210+(v-start)/(end-start)*1020
    for j,(method,color) in enumerate(zip(METHODS,COLORS)):
        y=top+j*35
        subset=[r for r in events if r['method']==method and start<=r['peak_s']<end]
        parts += [text(15,y+4,method+' (%d)'%len(subset),12),line(210,y,1230,y,'#ddd')]
        parts.extend(line(xf(r['peak_s']),y-9,xf(r['peak_s']),y+9,color) for r in subset)
    return parts


def overview(path,t,rate,events,name):
    start,end=0.,float(t[-1]+np.median(np.diff(t)))
    parts=begin(name+' — panoramica',870)
    p,xf=envelope(t,rate,start,end)
    parts+=p+[text(650,350,'Tempo assoluto (s)')]+lanes(events,start,end,390)
    parts += [text(30,630,'Conteggi per blocchi di 300 s (globale e locale separati). Ultimo blocco eventualmente corto.',13)]
    edges=np.r_[np.arange(start,end,300),end]
    for j,(method,color) in enumerate(zip(METHODS,COLORS)):
        h,_=np.histogram([r['peak_s'] for r in events if r['method']==method],edges)
        parts += [text(20,660+j*28,method,12),text(240,660+j*28,' | '.join(map(str,h)),13)]
    save(path,parts)


def zoom(path,t,rate,trains,events,start,end,name,kind):
    parts=begin(name+' — '+kind,960)
    parts += [text(30,51,'Valutare rate e raster prima dei marcatori. Non sono etichette biologiche convalidate.',13)]
    p,xf=envelope(t,rate,start,end,top=80,height=200)
    parts+=p+[text(650,323,'Tempo assoluto (s)'),text(15,360,'Raster SPK',13)]
    for ch,train in enumerate(trains):
        y=350+(ch+.5)/max(len(trains),1)*270
        a,b=np.searchsorted(train,[start,end])
        # Exact spike times; no amplitude inference or subsampling.
        parts.extend(line(xf(s),y-1.5,xf(s),y+1.5,'#444') for s in train[a:b])
    parts += [text(15,390,'%d canali'%len(trains),12),text(15,412,'ordine file SPK',12),
              text(30,650,'Eventi rilevati: confronto dei metodi, non ground truth.',13)]
    parts+=lanes(events,start,end,680)
    parts += [text(30,913,'Selezione disaccordi = campione arricchito. Annotare anche eventi non marcati da nessun metodo.',12)]
    save(path,parts)
