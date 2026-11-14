import assert from 'node:assert/strict';
import React from 'react';
import { after, before, test } from 'node:test';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

let vite;
let DrugOption;
let DrugPicker;
let searchIdentities;
let apiRequest;

before(async () => {
  vite = await createServer({ configFile: 'vite.config.js', server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
  ({ DrugOption, DrugPicker, searchIdentities } = await vite.ssrLoadModule('/src/DrugPicker.jsx'));
  ({ apiRequest } = await vite.ssrLoadModule('/src/api.js'));
});
after(async () => { await vite?.close(); });

test('verified product result displays provenance status without exposing structure', () => {
  const markup = renderToStaticMarkup(React.createElement(DrugOption, { item: {
    identity_id: 'product:123', kind: 'product', canonical_name: 'lidocaine 5 MG Topical Patch [Brand X]',
    model_compatible: true, ingredients: ['lidocaine'], smiles: 'CCN(CC)CC(=O)N',
  } }));
  assert.match(markup, /lidocaine 5 MG Topical Patch/);
  assert.match(markup, /Verified medicine\/product/);
  assert.match(markup, /Supported/);
  assert.doesNotMatch(markup, /CCN\(CC\)/);
});

test('verified combination products are identified as combinations', () => {
  const markup = renderToStaticMarkup(React.createElement(DrugOption, { item: {
    identity_id: 'product:456', kind: 'product', canonical_name: 'acetaminophen / codeine Oral Tablet',
    combination_product: true, ingredients: ['acetaminophen', 'codeine'], model_compatible: false,
  } }));
  assert.match(markup, /Verified combination product/);
});

test('unresolved identity is presented with neutral dataset label', () => {
  const markup = renderToStaticMarkup(React.createElement(DrugOption, { item: {
    identity_id: 'structure:dataset-structure-987xyz', kind: 'chemical_structure', structure_id: 'dataset-structure-987xyz',
    display_name: 'Chemical identity unavailable — Dataset Structure 001', canonical_name: null, model_compatible: false, pubchem_resolved: false,
    smiles: 'CCN(CC)CC(=O)N',
  } }));
  assert.match(markup, /Chemical identity unavailable — Dataset Structure 001/);
  assert.match(markup, /Chemical identity unresolved/);
  assert.doesNotMatch(markup, /CCN\(CC\)/);
});

test('medicine search uses the paginated medicine endpoint through the Vite proxy', async () => {
  const originalFetch = globalThis.fetch;
  let requestedUrl;
  globalThis.fetch = async url => {
    requestedUrl = url;
    return new Response(JSON.stringify({ items: [], total: 0, has_more: false }), { status: 200, headers: { 'Content-Type': 'application/json' } });
  };
  try {
    const payload = await apiRequest('/medicines/search?q=aspirin&limit=20&offset=0');
    assert.equal(requestedUrl, '/api/medicines/search?q=aspirin&limit=20&offset=0');
    assert.deepEqual(payload, { items: [], total: 0, has_more: false });
  } finally { globalThis.fetch = originalFetch; }
});

test('medicine and salt modes keep their separate search endpoints', async () => {
  const originalFetch = globalThis.fetch;
  const urls = [];
  globalThis.fetch = async url => {
    urls.push(url);
    return new Response(JSON.stringify({ items: [], total: 0, has_more: false }), { status: 200 });
  };
  try {
    await searchIdentities('medicine', 'aspirin', 0);
    await searchIdentities('salt', 'aspirin', 0);
    assert.match(urls[0], /^\/api\/medicines\/search\?/);
    assert.match(urls[1], /^\/api\/identities\/search\?/);
    assert.match(urls[1], /mode=salt/);
  } finally { globalThis.fetch = originalFetch; }
});

test('picker keeps independent mode control and selected identity summary', () => {
  const markup = renderToStaticMarkup(React.createElement(DrugPicker, {
    title: 'DRUG A', value: { identity_id: 'structure:x', kind: 'chemical_structure', display_name: 'Ethanol',
      structure_id: 'structure-x', model_compatible: true, pubchem_resolved: true, model_profile_id: 'mol-ethanol' },
    onSelect: () => {},
  }));
  assert.match(markup, /class="medicine-trigger__text">Ethanol/);
  assert.match(markup, /aria-expanded="false"/);
  assert.match(markup, /Prediction compatible — exact model profile resolved/);
});
