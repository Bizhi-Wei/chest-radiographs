"""Vector statistical figures, derived entirely from observed scores and paired estimates."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from v28_inputs import ROOT,OUT,HIST
from v28_rank import order
DIR=ROOT/'04_reports/deliverables/V28_priority_LOCAL'
DIR.mkdir(exist_ok=True,parents=True)
navy,teal,amber,gray,sky='#143855','#00786C','#BA4C26','#A4B2C0','#2A6098'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titleweight':'bold',
    'axes.titlecolor':navy,'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,
    'ytick.color':navy,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.55,'axes.edgecolor':'#9BAEBC','pdf.fonttype':42,'axes.titlesize':9,
    'xtick.labelsize':7.5,'ytick.labelsize':7.5,'xtick.major.size':2,'ytick.major.size':2})
def save(fig,name):
    fig.savefig(DIR/(name+'.pdf'),bbox_inches='tight',pad_inches=.07,metadata={'Author':'','CreationDate':None})
    plt.close(fig)
def first():
    h=pd.read_csv(HIST/'predictions.csv',float_precision='round_trip')
    m=h[(h.model=='MobileNetV3-Small')&(h.run=='baseline')].pivot(index='image_id',columns='pixels',values='probability')
    x,y=(np.argsort(order(m[z].values))+1 for z in [224,112])
    k=410
    fig,(a,b)=plt.subplots(1,2,figsize=(7.15,3.05),gridspec_kw={'wspace':.33,'width_ratios':[1,1]})
    a.set_title('A   Rank of each image',loc='left',pad=12)
    for mask,c in [((x>k)&(y>k),'#CBD4DA'),((x<=k)&(y<=k),navy),((x<=k)&(y>k),amber),((x>k)&(y<=k),teal)]:
        a.scatter(x[mask],y[mask],s=3.2,alpha=.76,edgecolors='none',c=c)
    a.set(xlim=(0,len(x)),ylim=(len(x),0),xlabel='Rank at 224 pixels',ylabel='Rank at 112 pixels',xticks=[1,k,820,1230,1639],yticks=[1,k,820,1230,1639])
    a.axhline(k,color=navy,lw=.65,ls='--')
    a.axvline(k,color=navy,lw=.65,ls='--')
    a.text(1420,210,'131 enter',ha='right',color=teal,fontsize=8,fontweight='bold',bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
    a.text(205,1480,'131 exit',ha='center',color=amber,fontsize=8,fontweight='bold',bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
    b.set_title('B   Composition of the top 410',loc='left',pad=12)
    r=pd.read_csv(OUT/'historical_lists.csv').query('model=="MobileNetV3-Small" and run=="baseline" and pixels==112 and k==410').iloc[0]
    stayed=int(r.p224-r.p_exits)
    for j,(change,pos,total,col) in enumerate([('Exits',r.p_exits,r.p224,amber),('Entries',r.p_entries,r.p_other,teal)]):
        b.bar(j,r.overlap,color=navy,width=.69)
        b.bar(j,k-r.overlap,bottom=r.overlap,color=col,width=.69)
        b.text(j,r.overlap*.5,f'Both lists\n{int(r.overlap)} images\n{stayed} positive',color='white',ha='center',va='center',linespacing=1.4,fontsize=8)
        b.text(j,(r.overlap+k)/2,f'{change}\n{int(k-r.overlap)} images\n{int(pos)} positive',color='white',ha='center',va='center',linespacing=1.3,fontsize=8)
        b.text(j,k+12,f'{int(total)} positive',ha='center',fontweight='bold',fontsize=8)
    b.set(ylim=(0,452),ylabel='Number of images',xticks=[0,1],xticklabels=['224 pixels','112 pixels'],yticks=[0,100,200,279,410])
    save(fig,'Figure_1')
def second():
    d=pd.read_csv(OUT/'paired_intervals.csv')
    names={'mobile':'MobileNetV3-Small','resnet':'ResNet18','dense':'DenseNet121'}
    groups={'Bangladesh':'BDCXR-3257','RSNA':'RSNA, age <18','internal':'Internal test'}
    fig,(a,b)=plt.subplots(1,2,figsize=(6.25,3.55),gridspec_kw={'wspace':.40})
    for axis,metric,title in [(a,'replaced','A   List replacement'),(b,'coverage112','B   Positive coverage at 112 pixels')]:
        sub=d[d.measure==metric]
        bound=max(abs(sub.low.min()),abs(sub.high.max()))*100
        step=5 if bound>10 else (2 if bound>4 else 1)
        limit=step*np.ceil(bound/step)
        right=step if metric=='replaced' else limit
        axis.set(xlim=(-limit,right),ylim=(-1.8,10.6),yticks=[],xlabel='Mixed minus single (percentage points)')
        axis.set_xticks(np.arange(-limit,right+.01,step))
        axis.set_title(title,loc='left',pad=12)
        axis.axvline(0,color='#718599',lw=.9,zorder=1)
        axis.grid(axis='x',lw=.4,color='#DBE3EA')
        axis.spines['left'].set_visible(False)
        for i,(g,label) in enumerate(groups.items()):
            if axis==a: axis.text(-.035,10-4*i,label,transform=axis.get_yaxis_transform(),ha='right',va='center',fontweight='bold',fontsize=8)
            if i: axis.axhline(10.5-4*i,color='#AEBECB',lw=.55,zorder=0)
            for j,(m,name) in enumerate(names.items()):
                y=9-4*i-j
                r=sub[(sub.dataset==g)&(sub.arch==m)].iloc[0]
                color=[teal,sky,amber][j]
                axis.plot([r.low*100,r.high*100],[y,y],lw=1.4,color=color)
                axis.plot(100*r.delta,y,'o',ms=5,color=color,mec='white',mew=.55)
                if axis==a: axis.text(-.035,y,name,transform=axis.get_yaxis_transform(),va='center',ha='right',fontsize=7.5,color=color)
    save(fig,'Figure_2')
if __name__=='__main__':
    first()
    if '--first' not in sys.argv: second()
