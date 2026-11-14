export const softmax = logits => {
  const max = Math.max(...logits);
  const exps = logits.map(value => Math.exp(value - max));
  const total = exps.reduce((sum, value) => sum + value, 0);
  return { exps, total, probabilities: exps.map(value => value / total) };
};

export const sigmoid = value => 1 / (1 + Math.exp(-value));
export const thresholdIndicator = (probability, threshold = 0.5) => Number(probability >= threshold);
export const clampNonnegative = value => Math.max(0, value);
export const symmetricPair = (a, b) => [
  ...a.map((value, i) => value + b[i]),
  ...a.map((value, i) => Math.abs(value - b[i])),
  ...a.map((value, i) => value * b[i]),
];
