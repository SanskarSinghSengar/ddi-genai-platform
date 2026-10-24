/** Format a model probability as a percentage without changing its value. */
export function formatProbabilityPercent(probability) {
  return `${(Number(probability) * 100).toFixed(2)}%`;
}
