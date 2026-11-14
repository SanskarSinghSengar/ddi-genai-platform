import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  atomFeatures, bondFeatures, prrExamples, severityDenominator, severityExponentials,
  severityLogits, severityProbabilities, sideEffectExamples, stages,
} from './data/guidedArchitecture.js';
import './guided.css';

const atomPoints = [[38,91],[93,47],[151,70],[204,42],[258,76],[288,136],[232,168],[169,149],[110,180],[62,149]];
const bonds = [[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8],[8,9],[9,0],[2,7],[1,8],[4,6]];

function MolecularSketch({ tone = 'blue', compact = false }) {
  return <svg className={`molecule-sketch molecule-sketch--${tone} ${compact ? 'is-compact' : ''}`} viewBox="0 0 326 220" role="img" aria-label="Illustrative molecular graph, not a real drug structure">
    <defs><radialGradient id={`atom-${tone}`}><stop stopColor={tone === 'teal' ? '#b1ffeb' : '#c0f5ff'}/><stop offset="1" stopColor={tone === 'teal' ? '#20ae91' : '#258ed1'}/></radialGradient></defs>
    {bonds.map(([a,b],i) => { const p=atomPoints[a],q=atomPoints[b]; return <g key={`${a}-${b}`} className="bond-draw" style={{'--delay':`${i*.07}s`}}><line x1={p[0]} y1={p[1]} x2={q[0]} y2={q[1]}/><circle r="3" className="bond-particle"><animateMotion dur={`${2.3+(i%3)*.3}s`} repeatCount="indefinite" begin={`${i*.11}s`} path={`M ${p[0]} ${p[1]} L ${q[0]} ${q[1]}`}/></circle></g>;})}
    {atomPoints.map(([x,y],i)=><g className="atom-node" key={i} style={{'--delay':`${i*.09}s`}}><circle className="atom-halo" cx={x} cy={y} r="15"/><circle cx={x} cy={y} r="6.5" fill={`url(#atom-${tone})`}/><text x={x} y={y+23}>{i+1}</text></g>)}
  </svg>;
}

function Vector({ count = 12, tone = 'blue', label }) {
  return <div className={`vector ${tone}`}><div className="vector-label"><span>{label}</span><b>{count} values shown</b></div><div className="vector-cells">{Array.from({length:count},(_,i)=><i key={i} style={{'--i':i}}/>)}</div></div>;
}

function Arrow({ horizontal = false }) { return <span className={`flow-arrow ${horizontal ? 'horizontal' : ''}`} aria-hidden="true">{horizontal?'→':'↓'}</span>; }

function StageInputs() {
  return <div className="inputs-stage">
    <div className="hypothesis-banner"><span>HYPOTHETICAL TEACHING SCENARIO</span><b>High-severity example · not a real drug pair or clinical claim</b></div>
    <div className="molecule-pair">
      {[['A','Hypothetical compound A','blue'],['B','Hypothetical compound B','teal']].map(([id,name,tone])=><article className={`input-molecule ${tone}`} key={id}>
        <header><i>{id}</i><div><small>FIXED ILLUSTRATIVE INPUT</small><b>{name}</b></div><span>NO REAL DRUG ID</span></header>
        <MolecularSketch tone={tone}/>
        <div className="schematic-smiles"><small>STRUCTURE NOTATION</small><code>atom · bond · atom · branch · ring</code><b>schematic tokens only · not SMILES</b></div>
      </article>)}
    </div>
    <div className="input-to-model"><span className="blue-pulse"/><b>Two inputs</b><i>→</i><span className="teal-pulse"/><b>shared encoders</b><i>→</i><b>one pair representation</b></div>
    <p className="source-caveat">The repository includes pair severity labels with raw SMILES, but no verified name-to-structure mapping for a named high-severity pair. These sketches are hypothetical and do not assert clinical severity.</p>
  </div>;
}

function GraphFeatureStage() {
  return <div className="graph-feature-stage">
    <div className="graph-visual-pair"><div className="graph-visual-card"><MolecularSketch tone="blue"/><b>Atom nodes · directed bond edges</b></div><div className="graph-visual-card"><MolecularSketch tone="teal"/><b>Same shared encoder for Drug B</b></div></div>
    <div className="feature-columns">
      <section className="feature-panel blue-panel"><header><b>7 atom categories</b><span>lookup → sum 7 embeddings → 64 values</span></header><ul>{atomFeatures.map((feature,i)=><li key={feature}><i>{String(i+1).padStart(2,'0')}</i>{feature}</li>)}</ul><Vector tone="blue" label="Atom state"/></section>
      <section className="feature-panel teal-panel"><header><b>4 bond categories</b><span>lookup → sum 4 embeddings → 64 values</span></header><ul>{bondFeatures.map((feature,i)=><li key={feature}><i>{String(i+1).padStart(2,'0')}</i>{feature}</li>)}</ul><Vector tone="teal" label="Directed edge state"/></section>
    </div>
    <div className="operation-ribbon"><span>LayerNorm</span><b>→</b><span>SiLU</span><b>→</b><span>64-dimensional learned representations</span></div>
    <small className="representation-note">Feature categories are inputs. Embedding values are learned by the model; no activations are loaded here.</small>
  </div>;
}

const messageOps = [
  ['Concatenate', 'source atom 64 + bond 64 → 128'],
  ['Message MLP', 'Linear 128 → 64 · SiLU · Linear 64 → 64'],
  ['Send directed messages', 'each bond sends from source atom to destination atom'],
  ['Aggregate by destination', 'sum incoming messages ÷ incoming degree'],
  ['Join previous state', 'atom state 64 + aggregate 64 → 128'],
  ['Update and residual', 'Linear 128 → 64 · SiLU · Dropout(0.0) · add prior state'],
  ['Normalize', 'LayerNorm → updated 64-dimensional atom state'],
];

function MessageStage({ layer = 1, pooling = false }) {
  return <div className="message-stage">
    <div className="message-diagram">
      <MolecularSketch tone={layer===1?'blue':'teal'}/>
      <div className="message-overlay"><span className="message-caption">DIRECTED EDGE MESSAGES · LAYER {layer}</span><div className="edge-message e1"/><div className="edge-message e2"/><div className="edge-message e3"/></div>
    </div>
    <div className="message-op-list">{messageOps.map(([name,detail],i)=><div className="message-op" key={name} style={{'--order':i}}><i>{String(i+1).padStart(2,'0')}</i><div><b>{name}</b><small>{detail}</small></div></div>)}</div>
    <div className="layer-callout"><b>Layer {layer}</b><span>{layer===1?'Every atom updates from its neighbors.':'A second layer repeats message passing with separate learned weights.'}</span><strong>64 values per atom</strong></div>
    {pooling&&<div className="pooling-lane"><div className="pool-nodes">{[1,2,3,4,5].map(n=><i key={n}><span>{n}</span></i>)}</div><Arrow horizontal/><div className="pool-equation"><b>Mean over atoms</b><small>sum node states ÷ atom count</small></div><Arrow horizontal/><div className="pool-output"><b>LayerNorm</b><span>→ Linear 64 → 64 → SiLU</span><strong>64-D molecular vector</strong></div></div>}
  </div>;
}

function PharmacologyStage() {
  return <div className="pharma-stage">
    <div className="pharma-fields">{[['INDICATION','TF-IDF unigram + bigram','TruncatedSVD → 32'],['WARNING','TF-IDF unigram + bigram','TruncatedSVD → 64'],['CYP450_Enzymes','training-fitted slots','16 slots']].map(([name,method,dim])=><article key={name}><span>{name}</span><b>{method}</b><small>{dim}</small><i className="field-particle"/></article>)}</div>
    <div className="pharma-assembly"><div className="preprocess-tags"><span>HTML decode</span><span>remove tags</span><span>normalize whitespace</span><span>missing-value flags × 3</span></div><div className="assemble-equation"><b>32</b><i>Indication</i><em>+</em><b>64</b><i>Warning</i><em>+</em><b>16</b><i>CYP slots</i><em>+</em><b>3</b><i>missingness</i><em>=</em><strong>115 features</strong></div><small>CYP slots: up to 14 fitted names + unknown + missing. TF-IDF vocabulary and SVD bases are fitted on training data.</small></div>
    <div className="encoder-pipeline"><div className="encoder-node input"><small>ENGINEERED FEATURES</small><b>115</b></div><Arrow horizontal/><div className="encoder-node"><small>LINEAR</small><b>115 → 128</b></div><Arrow horizontal/><div className="encoder-node"><small>GELU</small><b>nonlinear transform</b></div><Arrow horizontal/><div className="encoder-node"><small>DROPOUT</small><b>0.0</b></div><Arrow horizontal/><div className="encoder-node"><small>LINEAR + LAYERNORM</small><b>128 → 128</b></div><Arrow horizontal/><div className="encoder-node output"><small>LEARNED REPRESENTATION</small><b>128-D</b></div></div>
    <div className="truth-strip">Raw text → engineered inputs → learned representation. No TF-IDF weights, SVD values, or activations are shown.</div>
  </div>;
}

function FusionStage() {
  return <div className="fusion-stage">
    {['A','B'].map((drug,i)=><section className={`fusion-lane ${i?'teal-lane':'blue-lane'}`} key={drug}><header><b>DRUG {drug}</b><small>same weights shared across both drugs</small></header><div className="fusion-inputs"><div className="fusion-chip"><span>MOLECULAR GRAPH</span><b>64 dimensions</b></div><div className="fusion-plus">+</div><div className="fusion-chip pharma"><span>PHARMACOLOGY</span><b>128 dimensions</b></div></div><div className="fusion-arrow">↓ concatenate → 192 dimensions</div><div className="fusion-projection"><span>Linear 192 → 128</span><b>GELU</b><span>LayerNorm</span><i>128-D drug vector {drug}</i></div></section>)}
  </div>;
}

function PairStage() {
  return <div className="pair-stage">
    <div className="pair-inputs"><div>Drug A <b>128-D</b></div><span>+</span><div>Drug B <b>128-D</b></div></div>
    <div className="pair-operations">{[['A + B','128'],['abs(A − B)','128'],['A × B','128']].map(([label,dim],i)=><article key={label} style={{'--order':i}}><small>ELEMENT-WISE OPERATION</small><b>{label}</b><span>{dim} values</span></article>)}</div>
    <div className="pair-join"><Arrow/><div><b>Concatenate three vectors</b><span>128 + 128 + 128</span></div><Arrow/><strong>384-D pair representation</strong></div>
    <div className="pair-mlp"><div>Linear <b>384 → 128</b></div><i>GELU</i><div>Linear <b>128 → 64</b></div><strong>64-D shared pair vector</strong></div>
    <div className="swap-proof"><b>Why swapping A and B changes nothing</b><span>A+B = B+A</span><span>abs(A−B) = abs(B−A)</span><span>A×B = B×A</span></div>
  </div>;
}

function PredictionStage() {
  return <div className="prediction-stage">
    <div className="head-source"><Vector count={9} tone="blue" label="Shared pair vector · 64-D"/><span>branch to 3 heads</span></div>
    <div className="prediction-heads">
      <article className="prediction-head severity-head"><header><b>SEVERITY</b><span>3 logits → softmax</span></header><small>Illustrative logits z</small><div className="math-flow">{severityLogits.map((value,i)=><div key={i}><span>{['Major','Moderate','Minor'][i]}</span><code>{value.toFixed(2)}</code><i>→</i><code>{severityExponentials[i].toFixed(3)}</code></div>)}</div><div className="denominator">Σ exp(zᵢ) = <b>{severityDenominator.toFixed(4)}</b></div><div className="probability-bars">{severityProbabilities.map((prob,i)=><div key={i}><span>{['Major','Moderate','Minor'][i]}</span><i><b style={{width:`${prob*100}%`}}/></i><strong>{(prob*100).toFixed(1)}%</strong></div>)}</div><small className="math-caption">pᵢ = exp(zᵢ) / Σ exp(zⱼ) · probabilities sum to {severityProbabilities.reduce((a,b)=>a+b,0).toFixed(6)}</small></article>
      <article className="prediction-head side-head"><header><b>SIDE EFFECTS</b><span>50 logits → sigmoid → threshold 0.5</span></header><div className="target-chart">{sideEffectExamples.map(item=><i key={item.index} className={item.indicator?'positive':''} style={{height:`${Math.max(5,item.probability*100)}%`}} title={`Demo output ${item.index}: logit ${item.logit.toFixed(3)}, probability ${item.probability.toFixed(3)}, indicator ${item.indicator}`}/>)}</div><div className="target-legend"><span>50 synthetic outputs</span><b>{sideEffectExamples.reduce((sum,x)=>sum+x.indicator,0)} indicators = 1</b></div><small className="math-caption">σ(z)=1/(1+exp(−z)); indicator = 1 when p ≥ 0.5.</small><details className="output-details"><summary>Inspect all 50 illustrative results</summary><div className="result-table"><div className="result-row head"><span>Target</span><span>Logit</span><span>Probability</span><span>Indicator</span></div>{sideEffectExamples.map(item=><div className="result-row" key={item.index}><span>Demo {String(item.index).padStart(2,'0')}</span><span>{item.logit.toFixed(3)}</span><span>{item.probability.toFixed(3)}</span><b>{item.indicator}</b></div>)}</div></details></article>
      <article className="prediction-head prr-head"><header><b>PRR</b><span>50 raw values → max(0, value)</span></header><div className="target-chart prr-chart">{prrExamples.map(item=><i key={item.index} className={item.raw<0?'clamped':''} style={{height:`${Math.max(5,Math.min(100,item.output*20))}%`}} title={`Demo PRR ${item.index}: raw ${item.raw.toFixed(3)} → output ${item.output.toFixed(3)}`}/>)}</div><div className="target-legend"><span>negative raw values become zero</span><b>50 estimates</b></div><small className="math-caption">output = max(0, raw value). No sigmoid or softmax.</small><details className="output-details"><summary>Inspect all 50 illustrative estimates</summary><div className="result-table"><div className="result-row head"><span>Target</span><span>Raw value</span><span>Clamped</span><span/></div>{prrExamples.map(item=><div className="result-row" key={item.index}><span>Demo {String(item.index).padStart(2,'0')}</span><span>{item.raw.toFixed(3)}</span><b>{item.output.toFixed(3)}</b><span>{item.raw<0?'→ 0':''}</span></div>)}</div></details></article>
    </div>
    <p className="all-values-notice">All logits, probabilities, indicators, and PRR values above are deterministic synthetic examples for teaching. They are not outputs from the trained model.</p>
  </div>;
}

function DiagramBox({x,y,w,h,title,lines,tone='blue'}) {
  return <g className={`diagram-box ${tone}`}><rect x={x} y={y} width={w} height={h} rx="18"/><text className="box-title" x={x+22} y={y+34}>{title}</text>{lines.map((line,i)=><text className="box-line" key={i} x={x+22} y={y+66+i*27}>{line}</text>)}</g>;
}

function ArchitectureDiagram() {
  return <div className="architecture-scroll"><svg className="architecture-map" viewBox="0 0 1500 1640" role="img" aria-label="Complete top-to-bottom MultiTaskDDIModel architecture">
    <defs><marker id="arrowBlue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#55c9ff"/></marker><marker id="arrowTeal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#61e5c1"/></marker><marker id="arrowWhite" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#aec4d6"/></marker></defs>
    <text x="750" y="42" textAnchor="middle" className="diagram-kicker">MULTITASKDDIMODEL · VERIFIED ARCHITECTURE · NOT AN EXECUTION TRACE</text>
    <DiagramBox x={420} y={72} w={660} h={100} title="Two fixed hypothetical inputs" lines={['Drug A schematic graph   +   Drug B schematic graph','No real drug identity or SMILES']} tone="white"/>
    <path className="diagram-flow blue-flow" d="M 565 172 L 565 218 L 400 218 L 400 255" markerEnd="url(#arrowBlue)"/><path className="diagram-flow teal-flow" d="M 935 172 L 935 218 L 1100 218 L 1100 255" markerEnd="url(#arrowTeal)"/>
    <DiagramBox x={65} y={255} w={675} h={370} title="MOLECULAR GRAPH ENCODER · PER DRUG" lines={['SMILES → atom nodes + directed bond edges','Atom features: 7 categories × 64-D embeddings, sum + LayerNorm + SiLU','Bond features: 4 categories × 64-D embeddings, sum + LayerNorm + SiLU','GNN Layer 1: message 128 → 64 → 64; mean incoming by destination degree','Update 128 → 64; SiLU → Dropout(0.0) → residual add → LayerNorm','GNN Layer 2: same sequence, separate learned weights','Mean pool atoms → LayerNorm → Linear 64 → 64 → SiLU','Output: 64-D molecular vector']} tone="blue"/>
    <DiagramBox x={760} y={255} w={675} h={370} title="PHARMACOLOGY ENCODER · PER DRUG" lines={['Indication: cleaned text → TF-IDF (1–2 grams) → SVD 32','Warning: cleaned text → TF-IDF (1–2 grams) → SVD 64','CYP450: 16 slots (14 fitted + unknown + missing)','Three missingness indicators → assemble 115-D input','Linear 115 → 128 → GELU → Dropout(0.0)','Linear 128 → 128 → LayerNorm','Output: 128-D pharmacology vector']} tone="teal"/>
    <path className="diagram-flow blue-flow" d="M 400 625 L 400 674 L 600 674 L 600 706" markerEnd="url(#arrowBlue)"/><path className="diagram-flow teal-flow" d="M 1100 625 L 1100 674 L 900 674 L 900 706" markerEnd="url(#arrowTeal)"/>
    <DiagramBox x={310} y={706} w={880} h={125} title="PER-DRUG FUSION · SHARED FOR A AND B" lines={['Concatenate molecular 64 + pharmacology 128 = 192','Linear 192 → 128 → GELU → LayerNorm → 128-D drug vector']} tone="white"/>
    <path className="diagram-flow white-flow" d="M 750 831 L 750 866" markerEnd="url(#arrowWhite)"/>
    <DiagramBox x={310} y={866} w={880} h={170} title="SYMMETRIC PAIR REPRESENTATION" lines={['A + B       ·       abs(A − B)       ·       A × B','Concatenate 128 + 128 + 128 = 384-D','Each operation is invariant to swapping A and B']} tone="white"/>
    <path className="diagram-flow white-flow" d="M 750 1036 L 750 1072" markerEnd="url(#arrowWhite)"/>
    <DiagramBox x={430} y={1072} w={640} h={120} title="PAIR ENCODER" lines={['Linear 384 → 128 → GELU → Linear 128 → 64','Shared pair representation: 64 dimensions']} tone="white"/>
    <path className="diagram-flow white-flow" d="M 750 1192 L 750 1228 L 260 1228 L 260 1260" markerEnd="url(#arrowBlue)"/><path className="diagram-flow white-flow" d="M 750 1228 L 750 1260" markerEnd="url(#arrowTeal)"/><path className="diagram-flow white-flow" d="M 750 1228 L 1240 1228 L 1240 1260" markerEnd="url(#arrowWhite)"/>
    <DiagramBox x={45} y={1260} w={430} h={150} title="SEVERITY · 3" lines={['Linear → Major / Moderate / Minor logits','Softmax → 3 normalized probabilities']} tone="blue"/>
    <DiagramBox x={535} y={1260} w={430} h={150} title="SIDE EFFECTS · 50" lines={['Linear → 50 logits → sigmoid probabilities','Threshold 0.5 → 50 binary indicators']} tone="teal"/>
    <DiagramBox x={1025} y={1260} w={430} h={150} title="PRR · 50" lines={['Linear → 50 raw estimates','Inference clamp: max(0, value)']} tone="white"/>
    <path className="diagram-flow blue-flow" d="M 260 1410 L 260 1442 L 750 1442 L 750 1470" markerEnd="url(#arrowBlue)"/><path className="diagram-flow teal-flow" d="M 750 1410 L 750 1470" markerEnd="url(#arrowTeal)"/><path className="diagram-flow white-flow" d="M 1240 1410 L 1240 1442 L 750 1442 L 750 1470" markerEnd="url(#arrowWhite)"/>
    <DiagramBox x={280} y={1470} w={940} h={112} title="FINAL OUTPUT PANEL · SYNTHETIC TEACHING VALUES" lines={['Severity probabilities · 50 thresholded side-effect indicators · 50 clamped PRR estimates']} tone="white"/>
    <text x="750" y="1615" textAnchor="middle" className="diagram-note">No checkpoint is loaded · no API or prediction is run · example values are illustrative only</text>
  </svg></div>;
}

function StageContent({ index }) {
  if(index===0)return <StageInputs/>;
  if(index===1)return <GraphFeatureStage/>;
  if(index===2)return <MessageStage layer={1}/>;
  if(index===3)return <MessageStage layer={2} pooling/>;
  if(index===4)return <PharmacologyStage/>;
  if(index===5)return <FusionStage/>;
  if(index===6)return <PairStage/>;
  if(index===7)return <PredictionStage/>;
  return <ArchitectureDiagram/>;
}

export default function GuidedDemo() {
  const [stage,setStage]=useState(0);
  const [playing,setPlaying]=useState(true);
  const [speed,setSpeed]=useState(1);
  const rootRef=useRef(null);
  const current=stages[stage];
  const progress=useMemo(()=>((stage+1)/stages.length)*100,[stage]);

  useEffect(()=>{
    if(!playing)return undefined;
    const timer=window.setTimeout(()=>{
      if(stage>=stages.length-1)setPlaying(false);
      else setStage(value=>value+1);
    },7200/speed);
    return()=>window.clearTimeout(timer);
  },[playing,stage,speed]);

  useEffect(()=>{
    const svgs=rootRef.current?.querySelectorAll('svg')||[];
    svgs.forEach(svg=>{if(playing)svg.unpauseAnimations?.();else svg.pauseAnimations?.();});
    rootRef.current?.classList.toggle('simulation-paused',!playing);
  },[playing,stage]);

  const chooseStage=index=>{setPlaying(false);setStage(Math.max(0,Math.min(stages.length-1,index)));};
  const replay=()=>{setStage(0);setPlaying(true);};
  const start=()=>{if(stage===stages.length-1)setStage(0);setPlaying(true);};
  const previous=()=>chooseStage(stage-1);
  const next=()=>chooseStage(stage+1);

  return <main className="guided-app" ref={rootRef}>
    <header className="guided-header"><div className="title-lockup"><div className="logo-mark">∿</div><div><small>MODEL ARCHITECTURE WALKTHROUGH</small><h1>DDI Educational Simulator</h1></div></div><div className="persistent-demo-label"><i/>ILLUSTRATIVE VALUES · NOT MODEL PREDICTIONS</div></header>
    <div className="stage-progress"><div className="progress-top"><span>STAGE {String(stage+1).padStart(2,'0')} <i>/ {String(stages.length).padStart(2,'0')}</i></span><b>{current.tag}</b></div><div className="progress-track"><i style={{width:`${progress}%`}}/></div></div>
    <section className={`stage-window stage-${stage+1}`} key={current.title}>
      <div className="stage-heading"><div><span>{current.tag}</span><h2>{current.title}</h2><p>{current.explanation}</p></div><strong>{current.dims}</strong></div>
      <div className="stage-content"><StageContent index={stage}/></div>
    </section>
    <footer className="guided-controls"><div className="stepper"><button onClick={previous} disabled={stage===0} aria-label="Previous stage">← <span>Previous</span></button><button className="play-control" onClick={start}>Start</button><button onClick={()=>setPlaying(value=>!value)}>{playing?'Pause':'Resume'}</button><button onClick={next} disabled={stage===stages.length-1} aria-label="Next stage"><span>Next</span> →</button><button className="replay-control" onClick={replay}>Replay from start</button></div><div className="stage-pips" aria-label="Jump to demonstration stage">{stages.map((item,i)=><button key={item.title} onClick={()=>chooseStage(i)} className={i===stage?'current':i<stage?'complete':''} title={`${i+1}. ${item.title}`} aria-label={`Go to stage ${i+1}: ${item.title}`}/>)}</div><label className="speed-control">SPEED<select value={speed} onChange={event=>setSpeed(Number(event.target.value))}><option value="0.65">0.65×</option><option value="1">1×</option><option value="1.4">1.4×</option><option value="2">2×</option></select></label></footer>
    <div className="bottom-disclaimer">HYPOTHETICAL SCENARIO · SYNTHETIC TEACHING VALUES · NO CHECKPOINT OR API · NOT MEDICAL ADVICE</div>
  </main>;
}
