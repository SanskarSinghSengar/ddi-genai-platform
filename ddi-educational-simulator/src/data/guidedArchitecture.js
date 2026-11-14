import { clampNonnegative, sigmoid, softmax, thresholdIndicator } from './simulationMath.js';

export const stages = [
  { title: 'Two hypothetical inputs', tag: 'INPUTS', dims: 'Drug A + Drug B', explanation: 'A fixed hypothetical high-severity teaching scenario enters the model. The repository has severity labels but no verified drug-name mapping for a named high-severity pair, so these schematic molecules do not represent real drugs or a clinical interaction.' },
  { title: 'Molecular graph processing', tag: 'MOLECULAR INPUT', dims: 'N atoms × 7 features · E directed edges × 4 features', explanation: 'A real model input is parsed from SMILES into atoms and two directed edges per chemical bond. Seven categorical atom embeddings and four bond embeddings are each summed to 64 values, then normalized and activated with SiLU. The drawn structures here are schematic.' },
  { title: 'GNN message passing · Layer 1', tag: 'MOLECULAR ENCODER', dims: '64-wide atom and bond states', explanation: 'For every directed bond, the source atom state and bond embedding form a 128-value message input. The message MLP maps 128 → 64 → 64. Incoming messages are summed at each destination and divided by its incoming degree. A residual update and LayerNorm produce new atom states.' },
  { title: 'GNN Layer 2 and graph pooling', tag: 'MOLECULAR ENCODER', dims: 'N × 64 → mean pool → 64', explanation: 'A second message-passing layer repeats the same operation with separate learned weights. The encoder then averages atom states and applies LayerNorm, Linear 64 → 64, and SiLU to produce one 64-dimensional molecular vector.' },
  { title: 'Pharmacology encoder', tag: 'PHARMACOLOGY INPUT', dims: '115 → 128', explanation: 'Indication and Warning text are cleaned, vectorized with TF-IDF unigrams and bigrams, and reduced by training-fitted TruncatedSVD to 32 and 64 dimensions. CYP450 uses 16 slots; three missingness flags complete 115 inputs. The encoder is Linear 115 → 128, GELU, Dropout(0.0), Linear 128 → 128, LayerNorm.' },
  { title: 'Per-drug fusion', tag: 'DRUG REPRESENTATION', dims: '64 molecular + 128 pharmacology → 192 → 128', explanation: 'The shared molecular and pharmacology encoders process each drug. Their vectors concatenate to 192 values, then Linear 192 → 128, GELU, and LayerNorm make the per-drug representation.' },
  { title: 'Symmetric pair encoder', tag: 'PAIR REPRESENTATION', dims: '128 × 3 → 384 → 128 → 64', explanation: 'The two 128-vectors become A+B, abs(A−B), and A×B, concatenated to 384 values. Each operation is unchanged when A and B swap, so the representation is order-invariant. The pair MLP maps 384 → 128 → 64 with GELU after the first linear layer.' },
  { title: 'Three prediction heads', tag: 'ILLUSTRATIVE OUTPUTS', dims: '64 → 3 + 50 + 50', explanation: 'The shared 64-vector branches into three severity logits, 50 side-effect logits, and 50 raw PRR estimates. Softmax normalizes severity, sigmoid plus a 0.5 threshold makes side-effect indicators, and PRR is clamped at zero. Every number shown is synthetic teaching data.' },
  { title: 'Complete model architecture', tag: 'END-TO-END VIEW', dims: 'Two inputs → three task outputs', explanation: 'This map shows the verified model path from both hypothetical inputs through the shared molecular and pharmacology encoders, per-drug fusion, symmetric pair encoding, and all three output heads. The diagram describes architecture; it does not show a trained-model execution.' },
];

export const atomFeatures = [
  'Atomic number', 'Degree', 'Formal charge', 'Hybridization ID',
  'Aromaticity', 'Ring membership', 'Attached hydrogen count',
];

export const bondFeatures = [
  'Bond type ID', 'Conjugation', 'Ring membership', 'Stereochemistry ID',
];

export const severityLogits = [1.2, 0.25, -0.55];
export const severityExponentials = severityLogits.map(value => Math.exp(value));
export const severityDenominator = severityExponentials.reduce((sum, value) => sum + value, 0);
export const severityProbabilities = softmax(severityLogits).probabilities;

export const sideEffectExamples = Array.from({ length: 50 }, (_, index) => {
  const logit = Math.sin((index + 1) * 1.71) * 2.1;
  const probability = sigmoid(logit);
  return { index: index + 1, logit, probability, indicator: thresholdIndicator(probability) };
});

export const prrExamples = Array.from({ length: 50 }, (_, index) => {
  const raw = Math.cos((index + 2) * 1.13) * 3.2 - 0.25;
  return { index: index + 1, raw, output: clampNonnegative(raw) };
});
