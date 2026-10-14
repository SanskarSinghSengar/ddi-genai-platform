import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';
const PAGE_SIZE = Math.max(1, Math.min(100, Number(import.meta.env.VITE_CATALOG_PAGE_SIZE || 12)));

function DrugPicker({ title, value, onSelect }) {
  const [query, setQuery] = useState('');
  const [items, setItems] = useState([]);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [page, setPage] = useState({ total: 0, has_more: false });
  const [error, setError] = useState('');
  useEffect(() => {
    if (!open || value) return undefined;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setLoading(true); setError('');
      try {
        const response = await fetch(`${API}/drugs/search?q=${encodeURIComponent(query)}&limit=${PAGE_SIZE}&offset=0`, { signal: controller.signal });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Search failed');
        setItems(data.items || []); setPage(data);
      } catch (e) { if (e.name !== 'AbortError') setError(e.message || 'Could not reach the model service.'); }
      finally { if (!controller.signal.aborted) setLoading(false); }
    }, 300);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [query, open, value]);
  async function loadMore() {
    setLoading(true); setError('');
    try {
      const response = await fetch(`${API}/drugs/search?q=${encodeURIComponent(query)}&limit=${PAGE_SIZE}&offset=${items.length}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not load more results');
      setItems(previous => [...previous, ...(data.items || [])]); setPage(data);
    } catch (e) { setError(e.message || 'Could not load more results.'); }
    finally { setLoading(false); }
  }
  async function useSmiles() {
    setError('');
    setLoading(true);
    try {
      const response = await fetch(`${API}/drugs/resolve`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ identifier: query }) });
      const profile = await response.json();
      if (!response.ok) throw new Error(profile.detail || 'Invalid SMILES');
      onSelect({ ...profile, label: profile.display_name || 'Unknown compound' }); setOpen(false); setQuery('');
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }
  return <div className="picker">
    <label>{title}</label>
    <input aria-label={title} value={value ? (value.display_name || 'Unknown compound') : query} placeholder="Search compound name, molecule ID, or SMILES" onFocus={() => setOpen(true)} onChange={e => { onSelect(null); setQuery(e.target.value); setOpen(true); }} />
    {error && <small className="error">{error}</small>}
    {open && !value && <div className="options">
      {loading && <p className="search-state">Searching the full structure catalogue…</p>}
      {!loading && !error && items.length === 0 && <p className="search-state">No matching catalog structures. You can enter a valid SMILES below.</p>}
      {items.map(item => <button type="button" key={item.drug_id} onClick={() => { onSelect({ ...item, label: item.display_name }); setQuery(''); setOpen(false); }}><b>{item.display_name || 'Unknown compound'}</b><span>{item.drug_id} · {item.smiles.slice(0, 110)}{item.smiles.length > 110 ? '…' : ''}</span></button>)}
      {page.has_more && <button type="button" className="resolve-option" onClick={loadMore} disabled={loading}>Load more ({items.length} of {page.total})</button>}
      {query && <button type="button" className="resolve-option" onClick={useSmiles} disabled={loading}><b>Use typed value as SMILES</b><span>Uncatalogued structures have no local pharmacology text or evidence.</span></button>}
    </div>}
    {value && <div className="selected"><b>{value.display_name || 'Unknown compound'}</b><span>{value.drug_id}</span><code>{value.smiles.slice(0, 110)}{value.smiles.length > 110 ? '…' : ''}</code><button onClick={() => { onSelect(null); setOpen(true); }}>Change</button></div>}
  </div>;
}

function App() {
  const [a, setA] = useState(null), [b, setB] = useState(null);
  const [result, setResult] = useState(null), [busy, setBusy] = useState(false), [error, setError] = useState('');
  const [filter, setFilter] = useState('all'), [info, setInfo] = useState(null);
  useEffect(() => { fetch(`${API}/model/info`).then(r => r.ok ? r.json() : null).then(setInfo).catch(() => {}); }, []);
  async function analyze() {
    setBusy(true); setError(''); setResult(null);
    let analysisId = null;
    try {
      const response = await fetch(`${API}/predict`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ drug_a: a.drug_id, drug_b: b.drug_id }) });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || 'Analysis failed');
      analysisId = payload.analysis_id;
      const { analysis_id: id, ...prediction } = payload;
      setResult({ analysis_id: id, prediction, evidence: [], evidence_status: 'pending', genai_explanation: { status: 'pending', message: 'Evidence lookup and optional explanation are running separately.' }, interpretation: { summary: 'Model prediction is ready; source retrieval is in progress.' } });
    } catch (e) { setError(e.message || 'Analysis failed. Check the backend and model artifacts.'); }
    finally { setBusy(false); }
    if (analysisId) {
      try {
        const response = await fetch(`${API}/explain`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ analysis_id: analysisId }) });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || 'Explanation unavailable');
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
  return <main>
    <header><div className="brand">DDI <span>INTELLIGENCE</span></div><div className="header-meta">Multimodal research platform <span className="status-dot"/> model ready</div></header>
    <section className="hero"><p className="eyebrow">PREDICTION · EVIDENCE · TRANSPARENCY</p><h1>Explore a drug pair</h1><p>Select structures from the supplied dataset catalog. The trained model estimates severity, side effects, and PRR; retrieval and optional generation are separate from prediction.</p>
      <div className="selectors"><DrugPicker title="DRUG A" value={a} onSelect={setA}/><div className="plus">+</div><DrugPicker title="DRUG B" value={b} onSelect={setB}/></div>
      <button className="primary" disabled={!a || !b || busy || a.drug_id === b.drug_id} onClick={analyze}>{busy ? 'Analyzing…' : 'Analyze interaction'} <span>→</span></button>
      {a?.drug_id === b?.drug_id && <small className="error">Choose two different structures.</small>}{error && <p className="error">{error}</p>}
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
        <div className="table-wrap"><table><thead><tr><th>Event</th><th>Model score</th><th>Threshold output</th><th>Paired PRR estimate</th></tr></thead><tbody>{effects.map(event => { const prr = prediction.prr.find(p => p.name === event.name); return <tr key={event.name}><td>{event.name.replaceAll('_', ' ')}</td><td>{(event.probability * 100).toFixed(1)}%</td><td><span className={event.present ? 'pill yes' : 'pill'}>{event.present ? '1 · flagged' : '0 · not flagged'}</span></td><td>{prr ? prr.value.toFixed(3) : '—'}</td></tr>; })}</tbody></table></div><p className="footnote">Binary labels use the model’s fixed 0.5 threshold. PRR is a reporting-ratio estimate, not a probability or individual risk.</p>
      </article>
      <article className="card"><p className="eyebrow">50 REGRESSION OUTPUTS</p><h3>PRR estimates</h3><div className="table-wrap"><table><thead><tr><th>Event</th><th>Predicted PRR</th></tr></thead><tbody>{prediction.prr.map(item => <tr key={item.name}><td>{item.name.replaceAll('_', ' ')}</td><td>{item.value.toFixed(4)}</td></tr>)}</tbody></table></div></article>
      <div className="top-grid">
        <article className="card evidence"><p className="eyebrow">RETRIEVED EVIDENCE</p><h3>Source excerpts</h3>{result.evidence.length ? result.evidence.map(item => <div className="evidence-item" key={item.doc_id}><div className="source-line"><b>[{item.citation_id || 'source'}] {item.source}</b><span>relevance {(item.retrieval_score * 100).toFixed(1)}%</span></div><h4>{item.section}</h4><p>{item.text}</p><small>{item.title} · {item.url_or_identifier || 'No external URL in source data'} {item.source_references?.length ? `· source refs: ${item.source_references.join(', ')}` : ''}</small></div>) : <p>No sufficiently relevant evidence retrieved. Model outputs are shown separately.</p>}<p className="footnote">Local evidence comes from supplied dataset pharmacology text; underlying references have not been independently verified. No external labels were indexed.</p></article>
        <article className="card genai"><p className="eyebrow">OPTIONAL GENAI EXPLANATION</p><h3>Evidence-grounded interpretation</h3>{result.genai_explanation.status === 'available' ? <><p>{result.genai_explanation.summary}</p><p>{result.genai_explanation.severity_explanation}</p>{result.genai_explanation.top_side_effects?.map(item => <p key={item.event}><b>{item.event.replaceAll('_', ' ')}:</b> {item.explanation} {item.citations.map(c => `[${c}]`).join(' ')}</p>)}<p>{result.genai_explanation.safety_note}</p><small>Provider: {result.genai_explanation.provider}; citations are checked against retrieved evidence IDs.</small></> : <><p>{result.interpretation.summary}</p><p>{result.interpretation.evidence_note}</p><p>{result.genai_explanation.message || result.genai_explanation.safety_note}</p><small>{result.genai_explanation.status === 'pending' ? 'Prediction is visible while evidence/explanation loads.' : 'Configure an LLM provider to enable generated explanations. Prediction and retrieval remain available without it.'}</small></>}</article>
      </div>
    </section>}
    <footer><span>Model: {info?.version || 'loading'} · {info?.device || 'local'}</span><span>OOF results describe grouped validation only, not test performance.</span></footer>
  </main>;
}

createRoot(document.getElementById('root')).render(<App/>);
