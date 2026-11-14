import React, { useEffect, useRef, useState } from 'react';
import { API_BASE_URL, apiRequest } from './api.js';

const PAGE_SIZE = 20;
const searchCache = new Map();

export async function searchIdentities(mode, query, offset, signal, retryKey = 0) {
  const params = new URLSearchParams({ mode, q: query.trim(), limit: String(PAGE_SIZE), offset: String(offset) });
  const key = `${mode}\u0000${query.trim().toLocaleLowerCase()}\u0000${offset}`;
  if (retryKey === 0 && searchCache.has(key)) return searchCache.get(key);
  const endpoint = mode === 'medicine' ? '/medicines/search' : '/identities/search';
  if (mode === 'salt') params.set('mode', mode);
  const data = await apiRequest(`${endpoint}?${params}`, { signal });
  if (!Array.isArray(data.items) || typeof data.total !== 'number') {
    console.error('[identity-search] invalid response schema', data);
    throw new Error('DDI API search response is missing items or total.');
  }
  searchCache.set(key, data);
  return data;
}

export function drugSelectionLabel(item) {
  return item?.display_name || item?.canonical_name || item?.generic_name || 'Unresolved dataset identity';
}

function statusText(item) {
  if (item?.kind === 'product') return item?.combination_product ? 'Verified combination product' : 'Verified medicine/product';
  if (item?.pubchem_resolved) return item.product_relationship ? 'Verified medicine/product' : 'Chemical identity verified — product mapping unavailable';
  return 'Chemical identity unresolved';
}

export function DrugOption({ item, selected = false, disabled = false, onSelect = () => {} }) {
  const label = drugSelectionLabel(item);
  const brandNames = item.brand_names?.length ? `Brands: ${item.brand_names.join(', ')}` : '';
  const ingredientNames = (item.ingredients || []).join(', ');
  const relationship = item.product_relationship ? `RxCUI ${item.product_relationship.rxcui}${ingredientNames ? ` · Ingredients: ${ingredientNames}` : ''}` : ingredientNames;
  const info = [item.strength, item.dosage_form, brandNames, relationship].filter(Boolean).join(' · ');
  return <button type="button" disabled={disabled} className={`drug-option${selected ? ' is-selected' : ''}${disabled ? ' is-disabled' : ''}`}
    aria-label={`${label}. ${statusText(item)}. ${item.model_compatible ? 'Prediction compatible' : 'Prediction unsupported'}`}
    aria-selected={selected} onClick={() => onSelect(item)}>
    <span className="drug-option__copy"><b className="drug-option__name">{label}</b>
      <small className="drug-option__detail">{info || (item.kind === 'product' ? (item.ingredients || []).join(', ') : item.structure_id)}</small>
      <small className="drug-option__status">{statusText(item)} · {item.model_compatible ? 'Prediction compatible' : 'Prediction unsupported'}</small>
    </span><span className="drug-option__badge">{item.model_compatible ? 'Supported' : 'Identity only'}</span>
  </button>;
}

export function DrugPicker({ title, value, onSelect, otherValue }) {
  const [mode, setMode] = useState('medicine');
  const [query, setQuery] = useState('');
  const [items, setItems] = useState([]);
  const [offset, setOffset] = useState(0);
  const [total, setTotal] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [retry, setRetry] = useState(0);
  const activeRequest = useRef(null);

  function switchMode(nextMode) {
    if (nextMode === mode) return;
    activeRequest.current?.abort();
    activeRequest.current = null;
    setItems([]); setOffset(0); setTotal(0); setHasMore(false); setLoading(false); setError('');
    setMode(nextMode);
  }

  useEffect(() => {
    if (!open) return undefined;
    const controller = new AbortController();
    activeRequest.current?.abort();
    activeRequest.current = controller;
    let current = true;
    const timer = setTimeout(async () => {
      setLoading(true); setError(''); setItems([]); setTotal(0); setOffset(0); setHasMore(false);
      try {
        const data = await searchIdentities(mode, query, 0, controller.signal, retry);
        if (!current) return;
        setItems(data.items); setTotal(data.total); setOffset(data.items.length); setHasMore(Boolean(data.has_more));
      } catch (reason) { if (reason.name !== 'AbortError' && current) setError(reason.message || 'Local identity search failed.'); }
      finally { if (current && !controller.signal.aborted) setLoading(false); }
    }, mode === 'medicine' ? 275 : 180);
    return () => { current = false; clearTimeout(timer); controller.abort(); activeRequest.current?.abort(); activeRequest.current = null; };
  }, [open, mode, query, retry]);

  async function loadMore() {
    if (loading || !hasMore) return;
    const requestMode = mode;
    const requestQuery = query;
    const controller = new AbortController();
    activeRequest.current?.abort();
    activeRequest.current = controller;
    setLoading(true); setError('');
    try {
      const data = await searchIdentities(mode, query, offset, controller.signal);
      if (requestMode === 'medicine' && (controller.signal.aborted || activeRequest.current !== controller
          || mode !== requestMode || query !== requestQuery || !open)) return;
      setItems(current => [...current, ...(data.items || [])]); setOffset(offset + (data.items || []).length); setHasMore(Boolean(data.has_more));
    } catch (reason) {
      if (reason.name !== 'AbortError' && (requestMode === 'salt' || (activeRequest.current === controller && mode === requestMode && query === requestQuery))) {
        setError(reason.message || 'Could not load more identities.');
      }
    }
    finally {
      if (!controller.signal.aborted && (requestMode === 'salt' || activeRequest.current === controller)) setLoading(false);
      if (activeRequest.current === controller) activeRequest.current = null;
    }
  }

  const selectedLabel = value ? drugSelectionLabel(value) : 'Choose an identity';
  return <div className="picker identity-picker">
    <label className="picker-title">{title}</label>
    <button type="button" className={`medicine-trigger${open ? ' is-open' : ''}${value ? ' has-value' : ''}`} aria-expanded={open} onClick={() => setOpen(!open)}>
      <span className="medicine-trigger__text">{selectedLabel}</span><span className="medicine-trigger__chevron">⌄</span>
    </button>
    {value && <div className="identity-summary"><b>{selectedLabel}</b><span>{statusText(value)}</span><span>{value.model_compatible ? 'Prediction compatible — exact model profile resolved' : (value.compatibility_reason || 'Prediction unsupported for this identity')}</span>
      <small>{value.structure_id || value.product_rxcui || value.identity_id}</small></div>}
    {open && <div className="medicine-menu" data-api-base={API_BASE_URL}>
      <div className="identity-tabs" role="tablist" aria-label={`${title} search mode`}>
        <button type="button" role="tab" aria-selected={mode === 'medicine'} className={mode === 'medicine' ? 'active' : ''} onClick={() => switchMode('medicine')}>Medicine name</button>
        <button type="button" role="tab" aria-selected={mode === 'salt'} className={mode === 'salt' ? 'active' : ''} onClick={() => switchMode('salt')}>Salt / chemical identity</button>
      </div>
      <div className="medicine-search"><input aria-label={`${title} search`} value={query} onChange={event => setQuery(event.target.value)} placeholder={mode === 'medicine' ? 'Search generic or verified brand name' : 'Search name, synonym, structure ID, or SMILES'} autoFocus /></div>
      <div className="medicine-list" role="listbox" aria-label={`${title} ${mode} results`}>
        {items.map(item => {
          const itemStructures = item.structure_ids || (item.structure_id ? [item.structure_id] : []);
          const otherStructures = otherValue?.structure_ids || (otherValue?.structure_id ? [otherValue.structure_id] : []);
          const same = Boolean((otherValue?.model_profile_id && item.model_profile_id === otherValue.model_profile_id) || itemStructures.some(id => otherStructures.includes(id)));
          return <DrugOption key={item.identity_id} item={item} selected={value?.identity_id === item.identity_id} disabled={same}
            onSelect={selected => { onSelect(selected); setOpen(false); setQuery(''); }} />;
        })}
        {loading && <p className="medicine-state">{mode === 'medicine' ? 'Searching verified medicine names…' : 'Searching local records…'}</p>}
        {!loading && !items.length && !error && <p className="medicine-state">{query ? (mode === 'medicine' ? 'No verified medicine name matched this search.' : 'No matching local identities.') : mode === 'salt' ? 'Search or browse the 983 dataset structures.' : 'No verified medicines are available in the local catalogue.'}</p>}
        {error && <div className="medicine-state medicine-state--error" role="alert"><p>{error}</p><button type="button" onClick={() => setRetry(value => value + 1)}>Retry search</button></div>}
      </div>
      <div className="medicine-menu__footer"><span>{items.length} shown · {total} matches{mode === 'salt' && !query ? ' · 983 structures in dataset' : ''}</span>
        {hasMore && <button type="button" onClick={loadMore} disabled={loading}>Load more</button>}
      </div>
    </div>}
  </div>;
}
