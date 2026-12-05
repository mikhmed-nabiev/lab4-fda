"""Create the dataset card and a private exploratory notebook from saved records."""

import argparse
from collections import Counter
from pathlib import Path

from src.data import production as prod
from src.data.calibration import build as cal
from src.physics import fit_adapters as pm


def write(root):
    import nbformat as nb

    root = Path(root).resolve()
    m = prod.read(root / "private_manifest.json")
    a = prod.read(root / "private_audit.json")
    prod.read(
        root / "private_reservation.json"
    )  # Ensure the reservation exists.
    groups = [g for g in m["groups"] if g["accepted"]]
    fail = [g for g in m["groups"] if not g["accepted"]]
    complete = m["completed"]
    base = root.parents[1]
    size = sum(p.stat().st_size for p in root.rglob("*.json")) / 2**20
    lines = [
        "# Lab 4 primary dataset card",
        "",
        (
            "**Complete primary dataset.**"
            if complete
            else "**Incomplete production checkpoint — NOT a final dataset release.**"
        ),
        "",
        f"Accepted groups: {len(groups)}/640. Observations: {m['counts']['observations']}/3610. Pairs: {m['counts']['pairs']}.",
        "",
        "## Composition and partitions",
        "",
        "| Cohort | Structures | Train | Validation | Interpolation | Parameter OOD | Condition OOD |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for co, models in pm.COHORTS.items():
        c = Counter(g["partition"] for g in groups if g["cohort"] == co)
        lines.append(
            "| "
            + co
            + " | "
            + ", ".join(models)
            + " | "
            + " | ".join(f"{c[p]}/{n}" for p, n in cal.RELEASE_SPLITS)
            + " |"
        )
    lines += [
        "",
        "All group identities, seeds, partition membership and intervention allocations were retained from the previous private reservation. Profile and material-stratum assignments were balanced within partitions before freeze. Every nominal evaluation partition has two design slots per acquisition lane (four lanes, with the calibrated Euler independent-velocity lane repeated). Material counts differ by at most one. No supplementary impedance or earlier archives are included.",
        "",
        "## Records and private labels",
        "",
        str(a["counts"]),
        "",
        "Trusted shards retain the unchanged typed DAG, observed quantities and coordinates, private coefficients, intervention graph and complete numerical attempts. The inference export (only if complete) sorts by opaque record ID across all groups and contains no pairs, group IDs or private provenance. The exploration notebook is private; it exposes generating graph labels.",
        "",
        "## Accuracy and uncertainty",
        "",
        "Every committed group passed all existing numerical gates. Numerical metrics and dynamic Euler variation errors are in the group checkpoints. Matched distances are paired observations, not certified structural distances. Optional finite-budget candidate fits are private, not labels. Weak observations are retained.",
        "",
        f"Alternative fits actually run: {len(a['directional_fits'])}. Cross-group exact duplicates: {len(a['exact_cross_group_duplicates'])}. Replay mismatch: {a['perturbation_replay_mismatches']}; metadata mismatch: {a['metadata_mismatches']}; known excitation mismatch: {a['excitation_mismatches']}.",
        "",
        "## Leakage and held-out evaluation",
        "",
        "Group-disjoint metadata and initial snapshot diagnostics are reported in `private_audit.json`. A missing diagnostic means too few committed groups or only one structure. Held-out graph coverage is distinct from unseen operation types; the audit records both for available graphs. The fold is incomplete if the release is incomplete.",
        "",
        "## Cost",
        "",
        f"Saved JSON footprint: {size:.1f} MiB. Sum of group attempt durations: {sum(g['seconds'] for g in m['groups']):.1f} s. Wall time of generation run: {m['wall_seconds_this_run']:.1f} s. Maximum sampled process RSS among committed groups: {max((g['peak_rss_mib'] for g in groups), default=0):.1f} MiB.",
        "",
        "## Known limitations",
        "",
        "Euler dynamic-variation error can exceed total-field error; FEM mesh discretization uncertainty is not measured; candidate fits are finite-budget upper bounds. The public physical quantities and coordinates can legitimately reveal acquisition cohort, and physically matched samples can naturally resemble one another. The intended parameter and condition extrapolation intervals are distinct; intended material strata are not verified identifiability classes.",
    ]
    if fail:
        lines += ["", "## Exact production blocker", ""]
        for g in fail:
            lines.append(
                f"- {g['cohort']} slot {g['index']}, {g['partition']}, {g['profile']}, {g['regime']}: three reserved attempts exhausted. No thresholds or regimes changed. See the private attempt history for exact metrics."
            )
    lines += [
        "",
        "## Loader",
        "",
        "```python",
        "from src.data.release import TrustedDataset, InferenceDataset",
        "trusted = TrustedDataset('dataset/primary_v1', partition='train')",
        "observation, truth = trusted[0]",
        "for group_id, matched in trusted.iter_groups():",
        "    pass",
        "# Only for a complete release: InferenceDataset('dataset/primary_v1/inference')",
        "```",
        "",
    ]
    with (base / "docs/13_primary_dataset.md").open("x") as f:
        f.write("\n".join(lines))
    cells = [
        nb.v4.new_markdown_cell(
            "# Lab 4 primary dataset — private exploration\n\nRead-only analysis of the saved production records. **Never share these outputs as inference inputs:** they include graph labels and private lineage. If production halted, all figures describe only the committed subset."
        ),
        nb.v4.new_code_cell("""from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from IPython.display import display
base = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src/graph.py').exists())
sys.path.insert(0, str(base))
from src.data.release import TrustedDataset
from src.data.preflight import run as pf
root = base/'dataset/primary_v1'
m=json.loads((root/'private_manifest.json').read_text())
a=json.loads((root/'private_audit.json').read_text())
ds=TrustedDataset(root)
print('COMPLETE' if m['completed'] else 'INCOMPLETE — no released inference dataset')
print(m['counts'])
groups=pd.DataFrame(ds.groups.values())
display(pd.crosstab(groups.cohort,groups.partition))
display(pd.Series(a['counts'],name='record count'))"""),
        nb.v4.new_markdown_cell(
            "## Acquisition and physical parameters\n\nGroups, not intervention descendants, are the unit of experimental diversity."
        ),
        nb.v4.new_code_cell("""display(pd.crosstab([groups.cohort,groups.partition],groups.regime))
display(pd.crosstab([groups.cohort,groups.partition],groups.profile))
keys={'scalar':'c','acoustics':'rho0','euler':'gamma','ns':'nu','maxwell':'epsilon','plate':'mu','yeoh':'C10','rlc':'R'}
fig,axes=plt.subplots(2,4,figsize=(14,6),layout='constrained')
for ax,(co,key) in zip(axes.flat,keys.items()):
    sub=groups[groups.cohort==co]
    for part,g in sub.groupby('partition'):
        ax.hist([c[key] for c in g.config],bins=8,alpha=.55,label=part)
    ax.set(title=co,xlabel=key,ylabel='groups')
    if len(sub): ax.legend(fontsize=7)
plt.show()"""),
        nb.v4.new_markdown_cell(
            "## Representative measurements and exact mathematical DAGs\n\nEdges show ordered operation arguments. Equation-root pairs are highlighted. Grid plots show an actual middle-time slice, not interpolated data."
        ),
        nb.v4.new_code_cell("""def draw_dag(ax,g):
    G=nx.MultiDiGraph(); labels={}; depth={}
    for i,n in enumerate(g.nodes):
        G.add_node(i); labels[i]=str(n.op if n.kind=='operation' else n.value if n.kind=='constant' else n.name)
        depth[i]=1+max((depth[j] for j in n.args),default=-1)
        for k,j in enumerate(n.args): G.add_edge(j,i,order=k)
    for i in G: G.nodes[i]['depth']=depth[i]
    pos=nx.multipartite_layout(G,subset_key='depth',align='vertical')
    roots={i for pair in g.equations for i in pair}
    nx.draw_networkx(G,pos,labels=labels,node_size=700,font_size=7,arrowsize=10,
        node_color=['#f3b55b' if i in roots else '#c9dfef' for i in G],ax=ax)
    ax.set_axis_off();ax.set_title('Ordered expression DAG; roots in orange')

def draw_observation(ax,o):
    b=pf.responses(o)[0]; d=o.supports[b.support]; v=np.asarray(b.values)
    if b.value_shape: v=np.linalg.norm(v.reshape(d.sample_shape+(-1,)),axis=-1)
    if d.kind=='grid':
        if len(d.axes)==1: ax.plot(d.coordinates[0],v);ax.set_xlabel(d.axes[0])
        else:
            temporal=d.axes[0]=='t';q=v[len(v)//2] if temporal else v
            axes=d.axes[1:] if temporal else d.axes;coords=d.coordinates[1:] if temporal else d.coordinates
            while q.ndim>2:q=q[...,q.shape[-1]//2]
            if q.ndim==2:
                ax.imshow(q.T,origin='lower',aspect='auto',extent=(coords[0][0],coords[0][-1],coords[1][0],coords[1][-1]))
                ax.set(xlabel=axes[0],ylabel=axes[1])
            else: ax.plot(q)
    elif d.coordinates.shape[1]==1: ax.scatter(d.coordinates[:,0],v,s=8);ax.set_xlabel(d.axes[0])
    else:
        select=d.coordinates[:,0]==d.coordinates[:,0].max() if d.axes[0]=='load' else np.ones(len(v),dtype=bool)
        ax.scatter(d.coordinates[select,-2],d.coordinates[select,-1],c=v[select],s=3);ax.set(xlabel=d.axes[-2],ylabel=d.axes[-1],aspect='equal')
    ax.set_title(b.quantity+(' (norm)' if b.value_shape else '')+' ['+b.unit+']')

seen=set()
for gid,d in ds.iter_groups():
    co=ds.groups[gid]['cohort']
    if co in seen:continue
    seen.add(co);t=next(t for t in d.truth if t.provenance['variant']=='base' and t.provenance['kind']=='generated')
    o=next(o for o in d.observations if o.id==t.observation_id)
    fig,ax=plt.subplots(1,2,figsize=(14,5),layout='constrained');draw_observation(ax[0],o);draw_dag(ax[1],t.graph)
    fig.suptitle(co+' — '+t.provenance['structure']);plt.show()
    if len(seen)==groups.cohort.nunique():break"""),
        nb.v4.new_markdown_cell(
            "## Numerical accuracy and matched ambiguity\n\nNumerical error metrics differ by cohort. The Euler dynamic error is reported separately. Matched distances do not optimize nuisance parameters; finite-budget candidate fits are not certified minima."
        ),
        nb.v4.new_code_cell("""nums=[]
for g in ds.groups.values():
    for x in g['attempts'][-1]['results']:
        if x['level']==g['level']:
            z=x['metrics'];nums.append(dict(cohort=g['cohort'],structure=x['structure'],error=z.get('numerical_error'),dynamic=max(z.get('dynamic_refinement_errors',[np.nan]))))
num=pd.DataFrame(nums);display(num.groupby('cohort')[['error','dynamic']].agg(['median','max']))
fig,ax=plt.subplots(figsize=(10,4))
for i,(co,g) in enumerate(num.groupby('cohort')):
    ax.scatter(np.full(len(g),i),np.maximum(pd.to_numeric(g.error,errors='coerce'),1e-16),alpha=.6,label=co)
ax.set(yscale='log',ylabel='Recorded numerical error',xticks=range(num.cohort.nunique()),xticklabels=sorted(num.cohort.unique()));plt.show()
e=num[num.cohort=='euler']
if len(e):
    fig,ax=plt.subplots(figsize=(6,4));ax.scatter(e.error,e.dynamic,alpha=.6);ax.axvline(.01,ls='--',color='gray');ax.set(xscale='log',yscale='log',xlabel='Total-field refinement error',ylabel='Dynamic-field refinement error');plt.show()
dist=pd.DataFrame(a['matched_distances'])
if len(dist):
    display(dist.groupby(['source','target']).matched.agg(['count','median','min','max']))
    labels=[];values=[]
    for (source,target),g in dist.groupby(['source','target']):labels.append(source+' / '+target);values.append(np.maximum(g.matched,1e-16))
    fig,ax=plt.subplots(figsize=(10,max(3,len(labels)*.45)));ax.boxplot(values,vert=False,tick_labels=labels);ax.set(xscale='log',xlabel='Matched observation distance');plt.show()
fits=pd.DataFrame(a['directional_fits'])
if len(fits) and 'separation' in fits:display(fits.groupby(['source','target']).separation.agg(['count','median']))
else:print('No alternative fits in this checkpoint.')"""),
        nb.v4.new_markdown_cell("## Audit, held-out structures and resources"),
        nb.v4.new_code_cell("""display(a['leakage']);display(a['held_out_operator_coverage'])
print('Run wall time (s):',m['wall_seconds_this_run'])
print('JSON footprint (MiB):',sum(p.stat().st_size for p in root.rglob('*.json'))/2**20)
for g in m['groups']:
    if not g['accepted']:
        print('Exhausted:',g['cohort'],g['index'],g['partition'],g['profile'],g['regime'])"""),
    ]
    n = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
    )
    path = base / "notebooks/primary_dataset_exploration.ipynb"
    with path.open("x") as f:
        nb.write(n, f)
    print(path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    write(p.parse_args().root)
