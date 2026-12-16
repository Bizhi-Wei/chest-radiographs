"""Regenerate Figure 2 from the aggregate resampling endpoints."""
from pathlib import Path
R=Path(__file__).resolve().parent/'aggregate'
D=R.parent/'rebuilt'
D.mkdir(exist_ok=True)
models={'mobile':'MobileNet','resnet':'ResNet18','dense':'DenseNet121'}
sets={'Bangladesh':'BDCXR-3257','RSNA':'RSNA, age below 18','internal':'Internal test'}
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def intervals():
    z=pd.read_csv(R/'paired_seed_sensitivity.csv')
    navy,teal,gray='#103452','#00675E','#7E6387'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titleweight':'bold',
        'axes.titlecolor':navy,'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,
        'ytick.color':navy,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.55,'axes.edgecolor':'#9BAEBC','pdf.fonttype':42,'axes.titlesize':9,
        'xtick.labelsize':7.5,'ytick.labelsize':7.5,'xtick.major.size':2,'ytick.major.size':2})
    fig,(a,b)=plt.subplots(1,2,figsize=(6.4,4.05),gridspec_kw={'wspace':.26})
    for axis,metric,title in [(a,'replaced','A   List replacement'),(b,'coverage112','B   Positive coverage at 112 pixels')]:
        sub=z[z.measure==metric]
        left,right=(-22,6) if axis==a else (-11,13)
        axis.set(xlim=(left,right),ylim=(-1.6,10.6),yticks=[],xlabel='Mixed minus single (percentage points)')
        axis.set_xticks(np.arange(-20 if axis==a else -10,right,5))
        axis.set_title(title,loc='left',pad=8)
        axis.axvline(0,color='#718599',lw=.9,zorder=1)
        axis.grid(axis='x',lw=.4,color='#DBE3EA')
        axis.spines['left'].set_visible(False)
        for i,(g,label) in enumerate(sets.items()):
            if axis==a:axis.text(-.035,10-4*i,label,transform=axis.get_yaxis_transform(),ha='right',va='center',fontweight='bold',fontsize=8)
            if i: axis.axhline(10.5-4*i,color='#AEBECB',lw=.55,zorder=0)
            for j,(m,name) in enumerate(models.items()):
                y=9-4*i-j
                r=sub[(sub.dataset==g)&(sub.arch==m)].iloc[0]
                for key,off,col in [('conditional',.115,teal),('crossed',-.115,gray)]:
                    l,h=r[key+'_lower']*100,r[key+'_upper']*100
                    assert left<=l<=h<=right
                    axis.plot([l,h],[y+off]*2,lw=1.45,color=col)
                    axis.plot(r.difference*100,y+off,'o' if off>0 else 's',ms=3.9 if off>0 else 3.5,color=col,mec='white',mew=.45)
                if axis==a:axis.text(-.035,y,name,transform=axis.get_yaxis_transform(),va='center',ha='right',fontsize=7.5)
    fig.legend([Line2D([],[],color=teal,marker='o',ms=4),Line2D([],[],color=gray,marker='s',ms=4)],
               ['Model-conditional interval','Units and paired seeds (sensitivity)'],loc='upper center',bbox_to_anchor=(.43,-.005),ncol=2,frameon=False)
    fig.savefig(D/'Figure_2.pdf',bbox_inches='tight',pad_inches=.07,metadata={'Author':'','CreationDate':None})
    plt.close(fig)
if __name__=='__main__': intervals()
