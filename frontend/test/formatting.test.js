import assert from 'node:assert/strict';
import { test } from 'node:test';
import { formatProbabilityPercent } from '../src/formatting.js';

test('probability is scaled from 0–1 to a percentage with two decimal places', () => {
  assert.equal(formatProbabilityPercent(0.123456), '12.35%');
});

test('small nonzero probabilities remain visible without being inflated', () => {
  assert.equal(formatProbabilityPercent(0.0003), '0.03%');
  assert.equal(formatProbabilityPercent(0), '0.00%');
});
