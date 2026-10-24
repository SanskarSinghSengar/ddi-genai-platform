import assert from 'node:assert/strict';
import React from 'react';
import { after, before, test } from 'node:test';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

let vite;
let DrugOption;
let DrugPicker;

before(async () => {
  vite = await createServer({
    configFile: 'vite.config.js',
    server: { middlewareMode: true },
    appType: 'custom',
    logLevel: 'error',
  });
  ({ DrugOption, DrugPicker } = await vite.ssrLoadModule('/src/DrugPicker.jsx'));
});

after(async () => {
  await vite?.close();
});

test('dropdown option renders readable name first and molecule ID second, without SMILES', () => {
  const markup = renderToStaticMarkup(React.createElement(DrugOption, {
    item: {
      drug_id: 'mol-123abc',
      name_verified: true,
      selection_name: 'Lidocaine',
      smiles: 'CCN(CC)CC(=O)Nc1c(C)cccc1C',
    },
  }));

  assert.match(markup, /class="drug-option__name"[^>]*>Lidocaine/);
  assert.match(markup, /class="drug-option__id"[^>]*>mol-123abc/);
  assert.doesNotMatch(markup, /CCN\(CC\)/);
});

test('unverified systematic names fall back to an unresolved molecule label', () => {
  const markup = renderToStaticMarkup(React.createElement(DrugOption, {
    item: {
      drug_id: 'mol-987xyz',
      name_verified: false,
      selection_name: null,
      display_name: '2-(diethylamino)-N-(2,6-dimethylphenyl)acetamide',
      smiles: 'CCN(CC)CC(=O)Nc1c(C)cccc1C',
    },
  }));

  assert.match(markup, /Unresolved compound · mol-987xyz/);
  assert.doesNotMatch(markup, /diethylamino/);
});

test('selected structure is tucked into a closed details element', () => {
  const smiles = 'CCO';
  const markup = renderToStaticMarkup(React.createElement(DrugPicker, {
    title: 'DRUG A',
    value: { drug_id: 'mol-ethanol', name_verified: true, selection_name: 'Ethanol', smiles },
    onSelect: () => {},
  }));

  assert.match(markup, /<b class="selected__name"[^>]*>Ethanol/);
  assert.match(markup, /<details class="structure-details">/);
  assert.match(markup, /<summary>Structure details<\/summary><code>CCO<\/code>/);
});
