"""Figures from audited lane geometry, probability arrays and archived choices. No random draws."""
import json
import gzip
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/defense/2026-12/architecture_review'
F = OUT/'figures'
F.mkdir(exist_ok=True)
a = json.load(gzip.open(OUT/'trace.json.gz'))
H = a['steps']
M = np.load(ROOT/'build/pipeline/map.npz')
origin = H[0]['xy']
xy = M['xy']-origin
roads = xy[M['edges']]
S = np.array(a['state_ids'])
P = np.array(a['planning_ids'])
C = np.floor(M['xy'][S]/200)*200-origin
gps = np.array([r['xy'] for r in H])-origin
Z = xy[[42619, 35609, 35605, 35605]]
navy, blue, teal, rust, grey = '#153554', '#0069BA', '#007562', '#C15109', '#617689'
plt.rcParams.update({'font.size':9, 'axes.titlesize':10, 'axes.titleweight':'bold',
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.edgecolor':'#BCCBD5',
    'text.color':navy, 'axes.labelcolor':navy, 'xtick.color':grey, 'ytick.color':grey,
    'pdf.fonttype':42})

def save(fig, name):
    fig.savefig(F/(name+'.pdf'), bbox_inches='tight', pad_inches=.04, dpi=210,
                metadata={'CreationDate':None, 'ModDate':None})
    plt.close(fig)

def mapbase(ax, box, color='#c6d0d7', width=.5):
    ax.set(xlim=box[:2], ylim=box[2:], aspect='equal', xticks=[], yticks=[])
    ax.add_collection(LineCollection(roads, colors=color, linewidths=width, rasterized=True))
    for spine in ax.spines.values():
        spine.set_visible(False)

def scale(ax, length):
    l, r = ax.get_xlim()
    b, t = ax.get_ylim()
    x, y = l+.055*(r-l), b+.055*(t-b)
    ax.plot([x,x+length],[y,y],color=navy,lw=2)
    ax.text(x+length/2,y+.025*(t-b),f'{length} m',ha='center',fontsize=8,
            bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=.3))

def timeline():
    fig, ax = plt.subplots(figsize=(9.3,2.55))
    ax.set(xlim=(-.54,9.54),ylim=(-.3,3.72),yticks=[0,.93,1.86,2.79],
           yticklabels=['POI tích lũy','Khung gửi','Đoạn được chọn','Mốc nội bộ'],xticks=[])
    for j, label in enumerate(['Tạo Z1','Đổi Z2','Đổi Z3','Giữ Z3']):
        x = j*3
        ax.text(x,2.79,label,ha='center',va='center',weight='bold',color=rust)
        ax.text(x,1.86,['#10','#48','#02','#19'][j],ha='center',va='center',color=teal,weight='bold')
        ax.plot([x,min(9,x+2)],[1.42]*2,c=teal,lw=2)
        if j<3: ax.axvline(x+2.5,color='#ccd8df',lw=.7)
    for i,r in enumerate(H):
        ax.text(i,3.48,str(r['t'])+' s',ha='center',weight='bold',color=blue)
        ax.text(i,.93,str(i%3+1),ha='center',va='center',color=teal)
        ax.text(i,0,str(len(r['cache'])),ha='center',va='center',color=navy,weight='bold')
        if i%3: ax.text(i,2.79,'·',va='center',ha='center',fontsize=14)
    ax.tick_params(length=0)
    for spine in ax.spines.values(): spine.set_visible(False)
    save(fig,'timeline')

def rem():
    fig,(ax,bx) = plt.subplots(1,2,figsize=(9.5,3.55),gridspec_kw={'width_ratios':[1.2,1]})
    mapbase(ax,[-730,730,-545,545])
    points, mult = np.unique(xy, axis=0, return_counts=True)
    d = np.linalg.norm(points,axis=1)
    p = mult*np.exp(-d/200)/H[0]['rem']['total']
    ax.scatter(*points.T,s=7+3000*p,c=100*p,cmap='Blues',norm=PowerNorm(.35),rasterized=True)
    ax.scatter(0,0,c=blue,s=50,edgecolors='white',marker='o')
    ax.scatter(*Z[0],c=rust,s=53,edgecolors='white',marker='D')
    for label,loc,tag,c in [('GPS',(0,0),(235,-235),blue),('Z',Z[0],(-380,280),rust)]:
        ax.annotate(label,loc,xytext=tag,color=c,weight='bold',arrowprops=dict(arrowstyle='-',color=c))
    scale(ax,200)
    ax.set_title('Vùng quanh GPS ở giây 0')
    order=np.argsort(d)
    bx.plot(d[order],p[order].cumsum()*100,color=teal,lw=2)
    bx.set(xlim=(0,1400),ylim=(0,103),xlabel='Bán kính quanh GPS (m)',ylabel='Xác suất tích lũy (%)')
    bx.set_title('Xác suất Z nằm trong bán kính')
    for radius in (200,500,1000):
        v=p[d<=radius].sum()*100
        bx.plot(radius,v,'o',color=teal)
        bx.annotate(f'{v:.1f}%'.replace('.',','),(radius,v),xytext=(5,-15 if radius==1000 else 4),
                    textcoords='offset points',color=teal)
    bx.grid(axis='y',alpha=.2)
    fig.subplots_adjust(wspace=.32)
    save(fig,'rem')

def grid():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.6,3.9),gridspec_kw={'width_ratios':[1.26,1]})
    mapbase(ax,[-515,795,-525,495])
    ax.scatter(*xy.T,c=grey,s=3,rasterized=True)
    for corner in C:
        ax.add_patch(Rectangle(corner,200,200,lw=.65,edgecolor='#7e9eb7',facecolor='none'))
    ax.scatter(*xy[S].T,c=blue,s=20,edgecolor='white',linewidths=.5)
    for i in (435,505):
        ax.add_patch(Rectangle(C[i],200,200,lw=1.5,edgecolor=rust,facecolor='none'))
        ax.text(*(C[i]+[100,150]),str(i),ha='center',weight='bold',color=rust,
                bbox=dict(facecolor='white',pad=0,alpha=.88,edgecolor='none'))
    ax.set_title('Một đại diện cho mỗi ô có đường')
    scale(ax,200)
    mapbase(bx,[-4100,3150,-1220,6850],width=.34)
    bx.scatter(*xy[S].T,c='#99b8d1',s=3)
    bx.scatter(*xy[S[np.array(a['projection'])==18]].T,c=rust,s=10)
    bx.scatter(*xy[P].T,c=teal,s=16,marker='s',edgecolor='white',linewidths=.35)
    bx.annotate('Điểm 18',xy[P[18]],xytext=(805,1860),color=navy,ha='center',weight='bold',
                arrowprops=dict(arrowstyle='->',color=navy),bbox=dict(fc='white',ec='none',pad=1))
    bx.set_title('890 đại diện → 36 điểm chấm')
    scale(bx,1000)
    save(fig,'grid')

def heat():
    fig,axes=plt.subplots(1,3,figsize=(9.6,3.55))
    cells=[Rectangle(corner,200,200) for corner in C]
    norm=PowerNorm(.5,vmin=0,vmax=30)
    for ax,field,title in zip(axes,['before','predicted','posterior'],['Sau 40 s','Dự đoán ở 60 s','Cập nhật với Z mới']):
        mapbase(ax,[-860,1040,-940,960],color='#8494a5')
        v=np.array(H[3][field])*100
        patches=PatchCollection(cells,cmap='Blues',norm=norm,edgecolor='white',linewidth=.45,alpha=.88)
        patches.set_array(v)
        ax.add_collection(patches)
        ax.set_title(title)
        ax.add_patch(Rectangle(C[505],200,200,fill=False,edgecolor=rust,linewidth=1.8))
        ax.set_xlabel(('Ô 505  ·  %.2f%%'%v[505]).replace('.',','),color=rust,weight='bold')
        if field=='posterior': ax.scatter(*Z[1],color=rust,marker='D',s=33,edgecolor='white',zorder=4)
        scale(ax,400)
    fig.subplots_adjust(wspace=.05,bottom=.24)
    cb=fig.colorbar(patches,cax=fig.add_axes([.19,.048,.64,.032]),orientation='horizontal',ticks=[0,1,5,10,20,30])
    cb.ax.set_xlabel('Xác suất mỗi ô (%)')
    save(fig,'heat')

def segments():
    fig,axes=plt.subplots(1,3,figsize=(9.6,3.18))
    ac=H[3]['plan']['actions']
    old=set(H[2]['cache'])
    for ax,i in zip(axes,[17,40,48]):
        mapbase(ax,[-4170,3160,-1200,6800],width=.3)
        path=np.vstack([H[0]['q_ids'],ac[i]['frames']])
        for j,track in enumerate(xy[path].transpose(1,0,2)):
            ax.plot(*track.T,c=teal,lw=1.3)
            ax.scatter(*track[0],s=31,facecolor='white',edgecolor=teal,zorder=3)
            ax.scatter(*track[-1],s=16,color=teal,zorder=4)
        union=set()
        for frame in path[1:]:
            for s in frame: union.update(pools[s])
        assert len(union-old)==ac[i]['new']
        ax.scatter(*(M['poi_xy'][sorted(union-old)]-origin).T,c=rust,s=14,marker='x',zorder=5)
        ax.set_title(f'#{i}   ·   +{len(union-old)} POI',color=teal if i==48 else navy)
        ax.set_xlabel(['Điểm thấp nhất','Điểm cao nhất','Đã chọn'][[17,40,48].index(i)])
        scale(ax,1000)
    save(fig,'segments')

def kernel():
    fig,axes=plt.subplots(1,2,figsize=(9.7,2.8))
    for ax,t in zip(axes,[0,60]):
        ac=H[t//20]['plan']['actions']
        x=np.arange(len(ac))
        w,p=[[100*d[k] for d in ac] for k in ('w','p')]
        j=next(d['index'] for d in ac if d['selected'])
        ax.vlines(x,w,p,color=teal,lw=1.8)
        ax.scatter(x,w,marker='_',s=40,c=grey,label='Nền')
        ax.scatter(x,p,s=11,c=teal,label='Sau điều chỉnh')
        ax.scatter(j,p[j],s=32,color=rust,zorder=4)
        ax.annotate('#'+str(j),(j,p[j]),xytext=(0,-18 if not t else 9),textcoords='offset points',ha='center',color=rust,weight='bold')
        ax.set_title(f'{t} s   ·   {len(ac)} đoạn')
        ax.set_xlabel('Chỉ số đoạn trong lần chọn')
        ax.set_ylabel('Xác suất (%)')
        ax.grid(axis='y',alpha=.16)
        if t==0: ax.legend(frameon=False,loc='lower left')
    fig.subplots_adjust(wspace=.28)
    save(fig,'kernel')

def proof():
    fig,axes=plt.subplots(1,2,figsize=(9.6,2.28))
    values=[]
    for x in gps[:2]:
        prob=np.exp(-np.linalg.norm(xy-x,axis=1)/200)
        values.append(100*prob[42619]*7/prob.sum())
    for ax,v,labels,title in zip(axes,[values,[100*4/(4+2.437372),100*4*2.437372/(1+4*2.437372)]],
                                [['GPS 0 s','GPS 20 s'],['Cận dưới','Cận trên']],
                                ['Cùng mốc Z đầu tiên','Hai tuyến, xác suất ban đầu 80%']):
        ax.barh([1,0],v,color=[blue,teal],height=.46)
        ax.set(yticks=[1,0],yticklabels=labels,xlim=(0,max(v)*1.37),ylim=(-.6,1.65),xticks=[])
        for y,x in zip([1,0],v):
            ax.text(x+max(v)*.035,y,f'{x:.3f}%'.replace('.',','),va='center',weight='bold')
        ax.set_title(title)
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.subplots_adjust(wspace=.4)
    save(fig,'proof')

with np.load(ROOT/'build/pipeline/reply60.npz') as db:
    sig=db['signatures']
    pools={i:set(map(int,sig[db['access'][i]].ravel()))-{-1} for ac in H[3]['plan']['actions']
           for fr in ac['frames'] for i in fr}
timeline()
rem()
grid()
heat()
segments()
kernel()
proof()

def comparisons():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.5,2.6))
    t=[r['t'] for r in H]
    ax.step(t,[r['ledger']['spent_units'] for r in H],where='post',color=rust,lw=2)
    ax.scatter(t[::3],[1,3,5,6],s=30,color=rust)
    ax.set(xticks=t[::3],xticklabels=[str(v)+' s' for v in t[::3]],ylim=(0,7),yticks=[0,1,3,5,6])
    ax.set_title('Chi phí GPS đã dùng (đơn vị u)')
    j=np.arange(1,12)
    bound=np.cumprod(1+1/(j*(j+1)))
    bx.plot(j,bound,'o-',ms=4,color=teal)
    bx.axhline(2.437372,color=grey,ls='--')
    bx.text(1,2.466,'Cận chung 2,437372',color=grey)
    bx.scatter([4],[bound[3]],s=35,color=rust,zorder=3)
    bx.annotate('1,991',(4,bound[3]),xytext=(5,-17),textcoords='offset points',color=rust)
    bx.set(ylim=(1.38,2.6),xticks=[1,2,3,4,6,8,11],xlabel='Số lần chọn đoạn')
    bx.set_title('Cận tỷ số tích lũy qua kênh Q')
    for v in (ax,bx): v.grid(axis='y',alpha=.2)
    save(fig,'bounds')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.5,2.7))
    for name,color,label in [('current',grey,'Khung hiện tại'),('cache',teal,'Bộ nhớ phiên')]:
        ax.plot(t,[len(r[name]) for r in H],'o-',color=color,ms=3,label=label)
    ax.set_title('Số POI khác nhau')
    ax.legend(frameon=False,fontsize=8)
    bx.plot(t,[100*r['answers']['nearest_distance']['restaurant']['recall'] for r in H],
            'o-',color=rust,ms=4,label='Nhà hàng')
    bx.plot(t,[100*r['utility']['nearest_distance']['recall5'] for r in H],
            'o-',color=blue,ms=4,label='Trung bình sáu loại')
    bx.set_title('Recall@5 gần nhất (%)')
    bx.legend(frameon=False,fontsize=8,loc='lower right')
    bx.set(ylim=(0,105))
    for v in (ax,bx):
        v.set(xticks=t[::3],xticklabels=[str(val)+' s' for val in t[::3]])
        v.grid(axis='y',alpha=.2)
    save(fig,'utility')

comparisons()

def track_detail():
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.13))
    for ax, i in zip(axes, [17, 40, 48]):
        path = np.vstack([H[2]['q_ids'], H[3]['plan']['actions'][i]['frames']])
        trail = xy[path[:, 3]]
        x, y = trail[0]
        mapbase(ax, [x-365, x+188, y-321, y+87], color='#b0c0ca', width=.85)
        ax.plot(*trail.T, ':', color=teal, lw=2)
        ax.scatter(*trail.T, c=teal, s=32, zorder=5, edgecolor='white')
        ax.scatter(x,y,c=navy,s=35,zorder=6,edgecolor='white')
        times = {}
        for pt, t in zip(trail, (40, 60, 80, 100)):
            times.setdefault(tuple(pt), []).append(t)
        for coords, group in times.items():
            text = ('–'.join(map(str, (group[0], group[-1]))) if len(group)>1 else str(group[0]))+' s'
            shift = {40:(-11,6),60:(5,-2),80:(-30,8),100:(-18,-13)}[group[0]]
            if len(group)==3:
                shift=(-19,-17)
            ax.annotate(text,coords,xytext=shift,textcoords='offset points',fontweight='bold',
                        fontsize=8,bbox=dict(fc='white',ec='none',alpha=.88,pad=.3))
        ax.plot([x-343,x-243],[y+34]*2,color=navy,lw=2)
        ax.text(x-293,y+46,'100 m',ha='center',fontsize=8)
        ax.set_title(f'Q4   ·   #{i}', color=teal if i==48 else navy)
    save(fig, 'track')

track_detail()
