import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle,Polygon

root=Path(__file__).resolve().parents[1]
out=root/'docs/figures';out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.dpi':180})
navy='#16324f';teal='#087e8b';orange='#d77b32'
fig,ax=plt.subplots(figsize=(10.5,3.8));ax.set(xlim=(0,12),ylim=(0,4));ax.axis('off')
def box(x,y,w,h,label,color=navy):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.07',facecolor=color,edgecolor='none'))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',color='white',fontsize=11)
def arrow(x1,y1,x2,y2):ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,color=navy,lw=1.5))
box(.2,2.4,1.8,.85,'Activation /\nweight SRAM')
box(2.6,2.4,1.3,.85,'L0\nskew')
box(4.5,2.1,2.1,1.45,'8 × 8 array\n4-bit operands\n24-bit psums',teal)
box(7.2,2.4,1.4,.85,'OFIFO\nalign')
box(9.3,2.4,2.1,.85,'Psum SRAM\n+ stored Y0')
box(7.1,.4,2.8,.9,'SFU: sum / ReLU /\nshift-add / reconstruct',orange)
for x1,x2 in [(2,2.6),(3.9,4.5),(6.6,7.2),(8.6,9.3)]:arrow(x1,2.82,x2,2.82)
arrow(10.3,2.4,9.3,1.3);arrow(9.9,.85,10.8,2.4)
ax.add_patch(Polygon([(2.3,.1),(10.2,.1),(10.2,1.6),(8.9,1.6),(8.9,3.7),(2.3,3.7)],closed=True,fill=False,edgecolor=teal,linestyle='--',linewidth=1.2))
ax.text(2.4,.2,'Mapped corelet: SRAM and controller remain outside',color=teal,fontsize=9)
ax.text(.3,.9,'Port-level testbench\ncontrols every transfer',color=navy,fontsize=10)
fig.tight_layout();fig.savefig(out/'architecture.png',bbox_inches='tight');fig.savefig(out/'architecture.pdf',bbox_inches='tight');plt.close(fig)

sim=json.loads((root/'results/simulation.json').read_text())
v=[x for x in sim if x['case']=='video'];v.sort(key=lambda x:x['mode'])
fig,ax=plt.subplots(figsize=(6,3.2))
bars=ax.barh(['Conventional','Differential'],[x['cycles'] for x in v],color=[navy,teal],height=.52)
for b,row in zip(bars,v):ax.text(b.get_width()+2000,b.get_y()+b.get_height()/2,f"{row['cycles']:,}",va='center')
ax.set_xlim(0,v[0]['cycles']*1.23);ax.set_xlabel('Simulated controller cycles for four frames');ax.invert_yaxis()
ax.set_xticks([0,50000,100000,150000,200000],['0','50,000','100,000','150,000','200,000'])
ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.tight_layout();fig.savefig(out/'video_cycles.png',bbox_inches='tight');fig.savefig(out/'video_cycles.pdf',bbox_inches='tight');plt.close(fig)

history_path=root/'results/qat/history.json'
if history_path.exists():
    history=json.loads(history_path.read_text())
    fig,ax=plt.subplots(figsize=(6,3))
    for key,label,color in [('train_accuracy','Fine-tuning split',navy),('val_accuracy','Fine-tuning holdout',teal)]:
        ax.plot([x['epoch'] for x in history],[x[key] for x in history],label=label,color=color,marker='.',markersize=4)
    ax.set(xlabel='Epoch',ylabel='Accuracy (%)');ax.legend(frameon=False);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(out/'training.png',bbox_inches='tight');plt.close(fig)

fig,ax=plt.subplots(figsize=(6,3.2));ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off')
for r in range(2):
    for c in range(2):
        x,y=1+c*2,1+(1-r)*1.5
        ax.add_patch(Rectangle((x,y),1.8,1.3,facecolor=teal if r==c else navy))
        ax.text(x+.9,y+.65,f'W[{r},{c}]\n8 × 8',ha='center',va='center',color='white')
ax.text(1,4.3,'A 16 × 16 weight plane',fontsize=12,color=navy)
ax.text(5.5,3.1,'Y0 = W00 X0 + W01 X1\nY1 = W10 X0 + W11 X1',linespacing=2,color=navy)
ax.text(5.5,1.2,'Same 64 PEs\nAccumulate across input tiles\nReLU after the final tile',linespacing=1.6,color=navy)
fig.tight_layout();fig.savefig(out/'tiling.png',bbox_inches='tight');fig.savefig(out/'tiling.pdf',bbox_inches='tight');plt.close(fig)
