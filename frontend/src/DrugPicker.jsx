import React, { useEffect, useState } from 'react';

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';
const PAGE_SIZE = Math.max(1, Math.min(100, Number(import.meta.env.VITE_CATALOG_PAGE_SIZE || 12)));

export function drugSelectionLabel(profile) {
  if (profile?.name_verified && profile.selection_name) return profile.selection_name;
  return `Unresolved compound · ${profile?.drug_id || 'unknown ID'}`;
}

export function DrugOption({ item, onSelect = () => {} }) {
  const label = drugSelectionLabel(item);
  return <button
    type="button"
    className="drug-option"
    title={label}
    aria-label={`${label}, molecule ID ${item.drug_id}`}
    onClick={() => onSelect({ ...item, label })}
  >
    <b className="drug-option__name">{label}</b>
    <span className="drug-option__id">{item.drug_id}</span>
  </button>;
}

export function DrugPicker({ title, value, onSelect }) {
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
    setError(''); setLoading(true);
    try {
      const response = await fetch(`${API}/drugs/resolve`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ identifier: query }),
      });
      const profile = await response.json();
      if (!response.ok) throw new Error(profile.detail || 'Invalid SMILES');
      onSelect({ ...profile, label: drugSelectionLabel(profile) }); setOpen(false); setQuery('');
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }

  return <div className="picker">
    <label>{title}</label>
    <input
      aria-label={title}
      value={value ? drugSelectionLabel(value) : query}
      placeholder="Search drug name, molecule ID, or SMILES"
      onFocus={() => setOpen(true)}
      onChange={event => { onSelect(null); setQuery(event.target.value); setOpen(true); }}
    />
    {error && <small className="error">{error}</small>}
    {open && !value && <div className="options">
      {loading && <p className="search-state">Searching the structure catalogue…</p>}
      {!loading && !error && items.length === 0 && <p className="search-state">No matching catalog structures. You can enter a valid SMILES below.</p>}
      {items.map(item => <DrugOption key={item.drug_id} item={item} onSelect={selected => { onSelect(selected); setQuery(''); setOpen(false); }} />)}
      {page.has_more && <button type="button" className="resolve-option" onClick={loadMore} disabled={loading}>Load more ({items.length} of {page.total})</button>}
      {query && <button type="button" className="resolve-option" onClick={useSmiles} disabled={loading}>
        <b>Use typed value as SMILES</b><span>Uncatalogued structures have no local pharmacology text or evidence.</span>
      </button>}
    </div>}
    {value && <div className="selected">
      <b className="selected__name" title={drugSelectionLabel(value)}>{drugSelectionLabel(value)}</b>
      <span className="selected__id">{value.drug_id}</span>
      <details className="structure-details">
        <summary>Structure details</summary>
        <code>{value.smiles}</code>
      </details>
      <button type="button" onClick={() => { onSelect(null); setOpen(true); }}>Change</button>
    </div>}
  </div>;
}
