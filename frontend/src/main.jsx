import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { DrugPicker } from './DrugPicker.jsx';
import { API_BASE_URL, apiRequest } from './api.js';
import { formatProbabilityPercent } from './formatting.js';
import './style.css';

const API = API_BASE_URL;

function App() {
  const [a, setA] = useState(null), [b, setB] = useState(null);
  const [result, setResult] = useState(null), [busy, setBusy] = useState(false), [error, setError] = useState('');
  const [filter, setFilter] = useState('all'), [info, setInfo] = useState(null);
  useEffect(() => { fetch(`${API}/model/info`).then(r => r.ok ? r.json() : null).then(setInfo).catch(() => {}); }, []);
  async function analyze() {
    setBusy(true); setError(''); setResult(null);
    let analysisId = null;
    try {
      const checkParams = new URLSearchParams({ drug_a: a.identity_id, drug_b: b.identity_id });
      const check = await apiRequest(`/identities/compatibility/check?${checkParams}`);
      if (!check.compatible) throw new Error(check.reason || 'This pair is not supported by the model.');
      const payload = await apiRequest('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ drug_a: check.drug_a.model_profile_id, drug_b: check.drug_b.model_profile_id }) });
      analysisId = payload.analysis_id;
      const { analysis_id: id, ...prediction } = payload;
      setResult({ analysis_id: id, drugA: a.display_name || a.name || 'Drug A', drugB: b.display_name || b.name || 'Drug B', drugAId: check.drug_a.model_profile_id, drugBId: check.drug_b.model_profile_id, prediction, evidence: [], evidence_status: 'pending', genai_explanation: { status: 'pending', message: 'Evidence lookup and optional explanation are running separately.' }, interpretation: { summary: 'Model prediction is ready; source retrieval is in progress.' } });
    } catch (e) { setError(e.message || 'Analysis failed. Check the backend and model artifacts.'); }
    finally { setBusy(false); }
    if (analysisId) {
      try {
        const payload = await apiRequest('/explain', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ analysis_id: analysisId }) });
        setResult(current => current?.analysis_id === analysisId ? { ...current, ...payload } : current);
      } catch (e) {
        setResult(current => current?.analysis_id === analysisId ? { ...current, evidence_status: 'unavailable', genai_explanation: { status: 'unavailable', message: e.message || 'Evidence explanation unavailable.' } } : current);
      }
    }
  }
  function exportReport() {
    const blob = new Blob([JSON.stringify({ generated_at: new Date().toISOString(), research_prototype: true, ...result }, null, 2)], { type: 'application/json' });
    const link = document.createElement('a'); link.href = URL.createObjectURL(blob); link.download = 'ddi-interaction-report.json'; link.click(); URL.revokeObjectURL(link.href);
  }
  const prediction = result?.prediction;
  const effects = (prediction?.side_effects || []).filter(x => filter === 'all' || (filter === 'predicted' ? x.present : x.probability >= 0.5));
  const generated = result?.genai_explanation?.status === 'available' ? result.genai_explanation : null;
  const topEffects = (prediction?.side_effects || []).filter(x => x.present).slice(0, 3);
  const highPrr = (prediction?.prr || []).filter(x => Number.isFinite(x.value)).sort((x, y) => y.value - x.value).slice(0, 3);
  const evidence = result?.evidence || [];
  return <main>
    <header><div className="brand">DDI <span>INTELLIGENCE</span></div><div className="header-meta">Multimodal research platform <span className="status-dot"/> model ready</div></header>
    <section className="hero"><p className="eyebrow">PREDICTION · EVIDENCE · TRANSPARENCY</p><h1>Explore a drug pair</h1><p>Select structures from the supplied dataset catalog. The trained model estimates severity, side effects, and PRR; retrieval and optional generation are separate from prediction.</p>
      <div className="selectors"><DrugPicker title="DRUG A" value={a} otherValue={b} onSelect={setA}/><div className="plus">+</div><DrugPicker title="DRUG B" value={b} otherValue={a} onSelect={setB}/></div>
      <button className="primary" disabled={!a || !b || busy || !a.model_compatible || !b.model_compatible || a.model_profile_id === b.model_profile_id} onClick={analyze}>{busy ? 'Analyzing…' : 'Analyze interaction'} <span>→</span></button>
      {a && !a.model_compatible && <small className="error">Drug A is not prediction compatible: {a.compatibility_reason || 'no exact model profile was resolved'}.</small>}
      {b && !b.model_compatible && <small className="error">Drug B is not prediction compatible: {b.compatibility_reason || 'no exact model profile was resolved'}.</small>}
      {a?.model_profile_id && a.model_profile_id === b?.model_profile_id && <small className="error">Choose two different chemical structures.</small>}{error && <p className="error">{error}</p>}
    </section>
    <div className="notice"><b>Research decision support only.</b> Model predictions are not clinical evidence or patient-level risk. They do not replace a physician or pharmacist.</div>
    {prediction && <section className="results">
      <div className="results-heading"><div><p className="eyebrow">MODEL OUTPUT</p><h2>Interaction analysis</h2></div><button className="secondary" onClick={exportReport}>Export report ↓</button></div>
      <div className="top-grid">
        <article className="card severity"><p className="eyebrow">PREDICTED SEVERITY</p><strong>{prediction.severity.label}</strong><span className="large-score">{(prediction.severity.probability * 100).toFixed(1)}%</span><small>{prediction.severity.confidence_note}</small>
          <div className="probabilities">{Object.entries(prediction.severity.probabilities).map(([name, score]) => <div key={name}><span>{name}</span><div className="track"><i style={{ width: `${score * 100}%` }}/></div><b>{(score * 100).toFixed(0)}%</b></div>)}</div>
        </article>
        <article className="card"><p className="eyebrow">MODEL TRANSPARENCY</p><h3>How to read these estimates</h3><p>{prediction.explainability.description}</p><p>Uncertainty indicator: <b>{(prediction.explainability.severity_uncertainty * 100).toFixed(1)}%</b> (1 minus the largest class score; not calibrated).</p><p className="muted">Reference validation: severity F1 {info?.reference_oof_metrics?.severity_macro_f1?.toFixed(3) ?? '—'} on grouped five-fold OOF. These are not test-set metrics.</p></article>
      </div>
      <article className="card"><div className="section-heading"><div><p className="eyebrow">50 BINARY MODEL OUTPUTS</p><h3>Side-effect estimates</h3></div><select aria-label="Filter effects" value={filter} onChange={e => setFilter(e.target.value)}><option value="all">All 50</option><option value="predicted">Predicted present</option><option value="high">Score ≥ 0.5</option></select></div>
        <div className="table-wrap"><table><thead><tr><th>Event</th><th>Model score</th><th>Threshold output</th><th>Paired PRR estimate</th></tr></thead><tbody>{effects.map(event => { const prr = prediction.prr.find(p => p.name === event.name); return <tr key={event.name}><td>{event.name.replaceAll('_', ' ')}</td><td>{formatProbabilityPercent(event.probability)}</td><td><span className={event.present ? 'pill yes' : 'pill'}>{event.present ? '1 · flagged' : '0 · not flagged'}</span></td><td>{prr ? prr.value.toFixed(3) : '—'}</td></tr>; })}</tbody></table></div><p className="footnote">Binary labels use the model’s fixed 0.5 threshold. PRR is a reporting-ratio estimate, not a probability or individual risk.</p>
      </article>
      <article className="card"><p className="eyebrow">50 REGRESSION OUTPUTS</p><h3>PRR estimates</h3><div className="table-wrap"><table><thead><tr><th>Event</th><th>Predicted PRR</th></tr></thead><tbody>{prediction.prr.map(item => <tr key={item.name}><td>{item.name.replaceAll('_', ' ')}</td><td>{item.value.toFixed(4)}</td></tr>)}</tbody></table></div></article>
      <div className="top-grid">
        <article className="card evidence"><p className="eyebrow">RETRIEVED EVIDENCE</p><h3>Source excerpts</h3>{result.evidence.length ? result.evidence.map(item => <div className="evidence-item" key={item.doc_id}><div className="source-line"><b>[{item.citation_id || 'source'}] {item.source}</b><span>relevance {(item.retrieval_score * 100).toFixed(1)}%</span></div><h4>{item.section}</h4><p>{item.text}</p><small>{item.title} · {item.url_or_identifier || 'No external URL in source data'} {item.source_references?.length ? `· source refs: ${item.source_references.join(', ')}` : ''}</small></div>) : <p>No sufficiently relevant evidence retrieved. Model outputs are shown separately.</p>}<p className="footnote">Local evidence comes from supplied dataset pharmacology text; underlying references have not been independently verified. No external labels were indexed.</p></article>
        <article className="card genai explanation-card" aria-live="polite">
          <div className="explanation-heading"><div><p className="eyebrow">{generated ? 'OPTIONAL GENAI EXPLANATION' : 'AUTOMATED EXPLANATION'}</p><h3>Evidence-grounded interpretation</h3></div><span className={`explanation-status ${generated ? 'is-generated' : ''}`}>{generated ? `Generated · ${result.genai_explanation.provider}` : result.genai_explanation.status === 'pending' ? 'Retrieving evidence…' : 'Deterministic summary'}</span></div>
          <div className="explanation-section"><h4>Prediction Interpretation</h4><p>The model predicts <b>{prediction.severity?.label || 'severity unavailable'}</b>{Number.isFinite(prediction.severity?.probability) ? ` (top class score ${(prediction.severity.probability * 100).toFixed(1)}%)` : ''}. These are model scores, not clinical probabilities or patient-level risk.</p></div>
          <div className="explanation-section"><h4>Important Signals</h4><p>{topEffects.length ? <>Threshold-flagged side-effect estimates: <b>{topEffects.map(x => x.name.replaceAll('_', ' ')).join(', ')}</b>. {highPrr.length ? <>Largest reported PRR estimates include {highPrr.map(x => `${x.name.replaceAll('_', ' ')} (${x.value.toFixed(2)})`).join(', ')}.</> : 'No finite PRR estimates are available.'} Side-effect scores and PRR are separate outputs; neither establishes a clinical event or individual risk.</> : 'No side effects crossed the model’s fixed threshold. This does not establish absence of risk.'}</p></div>
          <div className="explanation-section"><h4>Evidence Context</h4>{evidence.length ? <><p>Retrieved excerpts describe individual-drug pharmacology, not direct evidence that this pair interacts. The interpretation below is limited to what those excerpts support.</p><ul className="evidence-context">{evidence.slice(0, 6).map((item, index) => { const ids = item.drug_ids || []; const names = ids.map(id => id === result.drugAId ? result.drugA : id === result.drugBId ? result.drugB : 'one of the selected drugs'); return <li key={item.doc_id || index}><b>[{item.citation_id || `source ${index + 1}`}] {names.join(', ')}</b> · {item.section || item.title || 'pharmacology field'}{item.url_or_identifier ? ` · ${item.url_or_identifier}` : ''}</li>; })}</ul>{generated && <><p>{generated.summary}</p>{generated.top_side_effects?.length > 0 && <><h4>Evidence-linked signal context</h4>{generated.top_side_effects.map(item => <p key={item.event}><b>{item.event.replaceAll('_', ' ')}:</b> {item.explanation} {item.citations?.map(c => `[${c}]`).join(' ')}</p>)}</>}{generated.evidence_quality && <small>{generated.evidence_quality}</small>}</>}</> : <p>{result.evidence_status === 'pending' ? 'Evidence retrieval is still in progress; the current interpretation uses prediction outputs only.' : 'No sufficiently relevant evidence was retrieved. Pair-specific pharmacological evidence is unavailable in the returned results.'}</p>}</div>
          <div className="explanation-section"><h4>Limitations</h4><p>{generated?.limitations?.join(' ') || 'This automated summary reports model outputs and retrieved metadata; it does not establish mechanisms, causation, or clinical significance. The local evidence corpus is dataset-derived and underlying references have not been independently verified.'}</p><p className="medical-note">Research decision support only. Not medical advice; consult a qualified clinician or pharmacist.</p>{generated && <small>Citations are restricted to IDs from the retrieved evidence.</small>}{!generated && result.genai_explanation?.status !== 'pending' && <small>{result.genai_explanation?.message || 'Optional LLM explanation is unavailable; deterministic output shown.'}</small>}</div>
        </article>
      </div>
    </section>}
    <footer><span>Model: {info?.version || 'loading'} · {info?.device || 'local'}</span><span>OOF results describe grouped validation only, not test performance.</span></footer>
  </main>;
}

createRoot(document.getElementById('root')).render(<App/>);
