"""Generate derived figures/tables only from the saved comparison artifacts."""
from pathlib import Path
import csv, json, shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parents[1]
RUN=ROOT/'research_baselines/final_comparison/runs/comparison_extension_20261024_04'
MET=json.loads((RUN/'comparison_metrics.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':10,'axes.labelsize':8,'figure.dpi':150,'savefig.dpi':400,'axes.spines.top':False,'axes.spines.right':False})
COLORS=['#555B66','#4477AA','#228833','#CC6677','#AA4499']
KEYS=['classical_extratrees','fingerprint_logistic','fingerprint_mlp','gatv2_corrected','multimodal_gnn_text']
LABELS=['ExtraTrees','Fingerprint Logistic','Fingerprint MLP','GATv2-inspired','Molecular GNN + Pharmacology']

def save(fig,name):
    fig.savefig(OUT/'figures'/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(OUT/'figures'/f'{name}.png',bbox_inches='tight',dpi=400)
    plt.close(fig)

def box(ax,xy,w,h,text,color='#EAF1F8',fs=8):
    p=FancyBboxPatch(xy,w,h,boxstyle='round,pad=0.02,rounding_size=0.04',facecolor=color,edgecolor='#536579',linewidth=1)
    ax.add_patch(p); ax.text(xy[0]+w/2,xy[1]+h/2,text,ha='center',va='center',fontsize=fs,wrap=True)

def arrow(ax,a,b):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,color='#536579',linewidth=1.1))

# Full computational architecture (vector PDF and print-resolution PNG).
fig,ax=plt.subplots(figsize=(7.2,4.2)); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis('off')
box(ax,(.25,4.0),2.0,1.1,'Drug A\nMolecular graph\nPharmacology (115-D)',fs=6)
box(ax,(.25,1.0),2.0,1.1,'Drug B\nMolecular graph\nPharmacology (115-D)',fs=6)
box(ax,(3.0,4.0),2.0,1.1,'Shared drug encoder\nGNN 64-D; pharma 128-D\nconcat + project 128-D',fs=6)
box(ax,(3.0,1.0),2.0,1.1,'Shared drug encoder\nGNN 64-D; pharma 128-D\nconcat + project 128-D',fs=6)
box(ax,(5.7,2.5),1.7,1.1,'Symmetric pair\nsum, |difference|,\nproduct','#E7F4EA',7)
box(ax,(8.15,4.35),1.45,.75,'Severity\n3 logits','#F5E8E8',7)
box(ax,(8.15,2.6),1.45,.75,'Events\n50 logits','#F5E8E8',7)
box(ax,(8.15,.85),1.45,.75,'PRR\n50 values','#F5E8E8',7)
arrow(ax,(2.25,4.55),(3.0,4.55)); arrow(ax,(2.25,1.55),(3.0,1.55))
arrow(ax,(5.0,4.55),(5.7,3.35)); arrow(ax,(5.0,1.55),(5.7,2.75))
for y in (4.72,2.97,1.22): arrow(ax,(7.4,3.05),(8.15,y))
ax.text(5,5.65,'Shared multimodal drug encoder; task-specific output heads',ha='center',fontsize=9,weight='bold')
save(fig,'architecture')

# Bond-aware message passing schematic.
fig,ax=plt.subplots(figsize=(6.8,2.8)); ax.set_xlim(0,10); ax.set_ylim(0,4); ax.axis('off')
coords={'u':(1.2,2.0),'v':(3.1,2.0),'w':(5.0,3.1),'x':(5.0,.9)}
for label,(x,y) in coords.items():
    ax.scatter([x],[y],s=850,c='#dceaf6',edgecolors='#34516d',zorder=3); ax.text(x,y,f'$h_{label}$',ha='center',va='center',zorder=4)
for a,b in [('u','v'),('v','w'),('v','x')]:
    (x1,y1),(x2,y2)=coords[a],coords[b]; ax.plot([x1,x2],[y1,y2],color='#778899',lw=2,zorder=1); ax.text((x1+x2)/2,(y1+y2)/2+.18,'$e_{uv}$' if (a,b)==('u','v') else 'bond',ha='center',fontsize=8)
box(ax,(6.35,2.35),1.5,.9,'Bond-aware\nmessage MLP')
box(ax,(6.35,.65),1.5,.9,'Degree-normalized\nneighbor sum')
box(ax,(8.35,1.55),1.45,1.0,'Residual node\nupdate + LayerNorm','#E7F4EA')
arrow(ax,(4.2,2),(6.35,2.75)); arrow(ax,(7.1,2.35),(7.1,1.55)); arrow(ax,(7.85,1.1),(8.35,1.95))
ax.text(5,3.75,'Two message-passing layers; graph-level mean pooling follows',ha='center',fontsize=9,weight='bold')
save(fig,'molecular_message_passing')

# Pharmacology flow.
fig,ax=plt.subplots(figsize=(6.8,2.6)); ax.set_xlim(0,10); ax.set_ylim(0,3.5); ax.axis('off')
box(ax,(.25,2.2),2.0,.8,'Indication text\nTF–IDF → SVD (32)','#F5EEDB')
box(ax,(.25,1.15),2.0,.8,'Warning text\nTF–IDF → SVD (64)','#F5EEDB')
box(ax,(.25,.1),2.0,.8,'CYP450 slots (16)\n+ 3 missingness flags','#F5EEDB')
box(ax,(3.1,1.15),1.6,.8,'Concatenate\n115 dimensions')
box(ax,(5.35,1.15),1.8,.8,'Linear + GELU\nDropout')
box(ax,(7.8,1.15),1.65,.8,'128-D projected\npharmacology')
for y in (2.6,1.55,.5): arrow(ax,(2.25,y),(3.1,1.55))
arrow(ax,(4.7,1.55),(5.35,1.55)); arrow(ax,(7.15,1.55),(7.8,1.55))
save(fig,'pharmacology')

# Fusion and shared task pipeline.
fig,ax=plt.subplots(figsize=(6.8,2.7)); ax.set_xlim(0,10); ax.set_ylim(0,3.7); ax.axis('off')
box(ax,(.2,2.2),1.55,.75,'Drug A vector\n$z_A$ (128-D)')
box(ax,(.2,.65),1.55,.75,'Drug B vector\n$z_B$ (128-D)')
box(ax,(2.25,1.45),2.0,.85,'[sum, |difference|,\nelementwise product]')
box(ax,(4.9,1.45),1.55,.85,'Pair projection\n64-D')
box(ax,(7.15,2.75),1.7,.65,'Severity head\n3 classes','#F5E8E8')
box(ax,(7.15,1.45),1.7,.65,'Event head\n50 labels','#F5E8E8')
box(ax,(7.15,.15),1.7,.65,'PRR head\n50 targets','#F5E8E8')
arrow(ax,(1.75,2.55),(2.25,2.05)); arrow(ax,(1.75,1.0),(2.25,1.7)); arrow(ax,(4.25,1.87),(4.9,1.87))
for y in (3.05,1.77,.47): arrow(ax,(6.45,1.87),(7.15,y))
save(fig,'multimodal_fusion')

# Evaluation workflow, clearly separating the untouched challenge test file.
fig,ax=plt.subplots(figsize=(7.1,2.8)); ax.set_xlim(0,10); ax.set_ylim(0,4); ax.axis('off')
box(ax,(.2,1.55),1.5,.9,'15,284 labeled\ntraining pairs')
box(ax,(2.15,1.55),1.55,.9,'Five unordered\npair-grouped folds')
box(ax,(4.2,1.55),1.7,.9,'Train-only fit +\ninner selection')
box(ax,(6.4,1.55),1.55,.9,'Held-out fold\nOOF prediction')
box(ax,(8.45,1.55),1.35,.9,'Common pooled\nmetrics','#E7F4EA')
for a,b in [((1.7,2.0),(2.15,2.0)),((3.7,2.0),(4.2,2.0)),((5.9,2.0),(6.4,2.0)),((7.95,2.0),(8.45,2.0))]: arrow(ax,a,b)
box(ax,(3.9,.15),2.2,.65,'Official test set: excluded','#F5E8E8',7)
ax.text(5,3.45,'Common seed 42 protocol; same outer rows for all five model configurations',ha='center',fontsize=9,weight='bold')
save(fig,'workflow')

# PRR comparison bars directly from common pooled JSON metrics.
rmse=[]; mae=[]
for key in KEYS:
    prr=MET['models'][key]['pooled_oof']['prr']; rmse.append(prr['masked_rmse']); mae.append(prr['masked_mae'])
fig,ax=plt.subplots(figsize=(7.0,3.4)); x=np.arange(len(KEYS)); width=.36
ax.bar(x-width/2,rmse,width,label='RMSE',color='#4477AA'); ax.bar(x+width/2,mae,width,label='MAE',color='#CC6677')
ax.set_xticks(x,LABELS,rotation=17,ha='right'); ax.set_ylabel('Error (PRR scale)'); ax.set_title('Masked PRR regression error — pooled grouped OOF'); ax.legend(frameon=False); ax.grid(axis='y',alpha=.22)
save(fig,'prr_error_comparison')
with (OUT/'tables/pooled_prr_metrics.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['model','masked_rmse','masked_mae','valid_cells','source'])
    for label,key in zip(LABELS,KEYS):
        p=MET['models'][key]['pooled_oof']['prr']; w.writerow([label,p['masked_rmse'],p['masked_mae'],p['valid_positive_entries'],'comparison_metrics.json'])

# P1 confusion matrices: saved OOF count matrix in the common metric record (not reconstructed).
p1=MET['models']['multimodal_gnn_text']['pooled_oof']['severity']; cm=np.asarray(p1['confusion_matrix_true_rows_predicted_columns'])
classes=p1['labels']; supports=np.asarray([p1['per_class'][c]['support'] for c in classes]); norm=cm/cm.sum(axis=1,keepdims=True)
for name,matrix,fmt,title in [('p1_confusion_raw',cm,'d','P1 severity confusion matrix — raw OOF counts'),('p1_confusion_normalized',norm,'.2f','P1 severity confusion matrix — row normalized')]:
    fig,ax=plt.subplots(figsize=(4.2,3.7)); im=ax.imshow(matrix,cmap='Blues'); ax.set_xticks(range(3),classes); ax.set_yticks(range(3),classes)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title(title+'\nGrouped five-fold OOF; support '+', '.join(f'{c}={int(s)}' for c,s in zip(classes,supports)),fontsize=8)
    threshold=(matrix.max()/2 if name.endswith('raw') else .5)
    for i in range(3):
        for j in range(3): ax.text(j,i,format(matrix[i,j],fmt),ha='center',va='center',color='white' if matrix[i,j]>threshold else '#17212b',fontsize=8)
    fig.colorbar(im,ax=ax,fraction=.046,pad=.04); save(fig,name)
with (OUT/'tables/p1_confusion_counts.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['actual','predicted','count','row_normalized']);
    for i,a in enumerate(classes):
        for j,p in enumerate(classes): w.writerow([a,p,int(cm[i,j]),float(norm[i,j])])

# Class-wise severity table from saved pooled P1 scores.
with (OUT/'tables/p1_severity_class_metrics.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['class','precision','recall','f1','support','source'])
    for c in classes:
        r=p1['per_class'][c]; w.writerow([c,r['precision'],r['recall'],r['f1'],r['support'],'comparison_metrics.json'])

with (OUT/'tables/severity_classwise_all_models.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['model','class','precision','recall','f1','support','source'])
    for label,key in zip(LABELS,KEYS):
        sev=MET['models'][key]['pooled_oof']['severity']
        for c in sev['labels']:
            r=sev['per_class'][c]
            w.writerow([label,c,r['precision'],r['recall'],r['f1'],r['support'],'comparison_metrics.json'])

