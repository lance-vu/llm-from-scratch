/**
 * Deterministic client-side Transformer math pipeline.
 *
 * Pedagogical anchor: Sebastian Raschka's "Build a Large Language Model (From Scratch)"
 * - Chapter 2: Tokenization & token + positional embeddings
 * - Chapter 3: Scaled dot-product self-attention with toggleable causal masking
 * - Chapter 5: Output logits, temperature scaling, top-k filtering, and softmax probabilities
 *
 * Every calculation is real, deterministic matrix/vector arithmetic using the weights
 * in `src/lib/toyWeights.ts`. Zero hardcoded attention weights or probabilities.
 */

import {
  EMBEDDING_DIM,
  HEAD_DIM,
  LM_HEAD_WEIGHTS,
  MAX_CONTEXT_LENGTH,
  POSITIONAL_EMBEDDINGS,
  TOKEN_EMBEDDINGS,
  TOKEN_TO_ID,
  UNK_TOKEN,
  VOCAB,
  VOCAB_SIZE,
  W_KEY,
  W_QUERY,
  W_VALUE,
} from "./toyWeights";

export interface TokenizedToken {
  index: number;
  rawText: string;
  normalizedText: string;
  tokenId: number;
  vocabToken: string;
  isUnknown: boolean;
}

export interface TokenizationResult {
  inputText: string;
  tokens: TokenizedToken[];
  tokenIds: number[];
  truncatedCount: number;
}

export interface EmbeddingBreakdown {
  tokenEmbeddings: number[][];
  positionalEmbeddings: number[][];
  inputEmbeddings: number[][];
}

export interface SelfAttentionResult {
  queries: number[][];
  keys: number[][];
  values: number[][];
  rawScores: number[][];
  scaleFactor: number;
  scaledScores: number[][];
  maskedScores: number[][];
  attentionWeights: number[][];
  contextVectors: number[][];
  causalMaskApplied: boolean;
}

export interface TokenProbability {
  tokenId: number;
  token: string;
  logit: number;
  scaledLogit: number;
  maskedByTopK: boolean;
  probability: number;
}

export interface NextTokenDistribution {
  logits: number[];
  scaledLogits: number[];
  temperature: number;
  topK: number;
  probabilities: TokenProbability[];
  sortedProbabilities: TokenProbability[];
  topPrediction: TokenProbability | null;
}

export interface TransformerOptions {
  causalMask?: boolean;
  includePositional?: boolean;
  temperature?: number;
  topK?: number;
  maxContextLength?: number;
}

export interface TransformerPipelineResult {
  tokenization: TokenizationResult;
  embeddings: EmbeddingBreakdown;
  selfAttention: SelfAttentionResult;
  nextToken: NextTokenDistribution | null;
  options: Required<TransformerOptions>;
}

const TOKEN_SPLIT_REGEX = /([,.:;?_!"'()]|--|\s+)/;
const PUNCTUATION_NO_LEADING_SPACE = /^[,.:;?!)\]]$/;

// ---------------------------------------------------------------------------
// Deterministic Linear Algebra Primitives
// ---------------------------------------------------------------------------

/**
 * Computes the dot product of two equal-length vectors: sum_k (a[k] * b[k]).
 */
export function dotProduct(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) {
    throw new Error(
      `dotProduct dimension mismatch: ${a.length} !== ${b.length}`
    );
  }
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

/**
 * Element-wise vector addition: a + b.
 */
export function addVectors(a: readonly number[], b: readonly number[]): number[] {
  if (a.length !== b.length) {
    throw new Error(
      `addVectors dimension mismatch: ${a.length} !== ${b.length}`
    );
  }
  return a.map((val, i) => val + b[i]);
}

/**
 * Transposes a 2D matrix of shape [rows, cols] into [cols, rows].
 */
export function transpose(matrix: readonly (readonly number[])[]): number[][] {
  if (matrix.length === 0) {
    return [];
  }
  const rows = matrix.length;
  const cols = matrix[0].length;
  const result: number[][] = Array.from({ length: cols }, () =>
    new Array<number>(rows).fill(0)
  );
  for (let r = 0; r < rows; r++) {
    if (matrix[r].length !== cols) {
      throw new Error("transpose received a jagged matrix");
    }
    for (let c = 0; c < cols; c++) {
      result[c][r] = matrix[r][c];
    }
  }
  return result;
}

/**
 * Standard matrix multiplication: (A @ B)[i][j] = sum_k A[i][k] * B[k][j].
 */
export function matMul(
  a: readonly (readonly number[])[],
  b: readonly (readonly number[])[]
): number[][] {
  if (a.length === 0) {
    return [];
  }
  if (b.length === 0) {
    throw new Error("matMul cannot multiply non-empty A with empty B");
  }
  const aRows = a.length;
  const aCols = a[0].length;
  const bRows = b.length;
  const bCols = b[0].length;

  if (aCols !== bRows) {
    throw new Error(
      `matMul shape mismatch: (${aRows}x${aCols}) @ (${bRows}x${bCols})`
    );
  }

  const out: number[][] = Array.from({ length: aRows }, () =>
    new Array<number>(bCols).fill(0)
  );

  for (let i = 0; i < aRows; i++) {
    const rowA = a[i];
    if (rowA.length !== aCols) {
      throw new Error("matMul received a jagged left matrix");
    }
    for (let j = 0; j < bCols; j++) {
      let sum = 0;
      for (let k = 0; k < aCols; k++) {
        sum += rowA[k] * b[k][j];
      }
      out[i][j] = sum;
    }
  }
  return out;
}

/**
 * Numerically stable softmax over a 1D vector of scores/logits.
 *
 * Subtracts the maximum finite score before exponentiating to prevent overflow.
 * Entries equal to `-Infinity` (e.g., from causal or top-k masking) map to exact `0`.
 */
export function softmaxRow(scores: readonly number[]): number[] {
  if (scores.length === 0) {
    return [];
  }

  let maxFinite = -Infinity;
  for (let i = 0; i < scores.length; i++) {
    const val = scores[i];
    if (Number.isFinite(val) && val > maxFinite) {
      maxFinite = val;
    }
  }

  // Guard against degenerate rows where every score is -Infinity (or NaN).
  if (maxFinite === -Infinity) {
    return new Array<number>(scores.length).fill(0);
  }

  const exps = new Array<number>(scores.length);
  let sumExp = 0;
  for (let i = 0; i < scores.length; i++) {
    const val = scores[i];
    if (val === -Infinity || Number.isNaN(val)) {
      exps[i] = 0;
    } else {
      const e = Math.exp(val - maxFinite);
      exps[i] = e;
      sumExp += e;
    }
  }

  if (sumExp === 0) {
    return new Array<number>(scores.length).fill(0);
  }

  return exps.map((e) => e / sumExp);
}

// ---------------------------------------------------------------------------
// Stage 1: Tokenization (Chapter 2)
// ---------------------------------------------------------------------------

/**
 * Splits raw text into words & punctuation, maps each to a vocabulary ID
 * (falling back to `<|unk|>` for out-of-vocabulary tokens), and keeps the most
 * recent `maxContextLength` tokens if the prompt exceeds the context window.
 */
export function tokenizeText(
  text: string,
  maxContextLength: number = MAX_CONTEXT_LENGTH
): TokenizationResult {
  const trimmed = text.trim();
  if (!trimmed) {
    return {
      inputText: text,
      tokens: [],
      tokenIds: [],
      truncatedCount: 0,
    };
  }

  const rawParts = trimmed
    .split(TOKEN_SPLIT_REGEX)
    .filter((part) => part.trim().length > 0);

  const safeLimit = Math.max(1, Math.floor(maxContextLength));
  const truncatedCount = Math.max(0, rawParts.length - safeLimit);
  const keptParts =
    rawParts.length > safeLimit ? rawParts.slice(-safeLimit) : rawParts;

  const unkId = TOKEN_TO_ID[UNK_TOKEN] ?? 0;

  const tokens: TokenizedToken[] = keptParts.map((rawText, index) => {
    const normalizedText = rawText.toLowerCase();
    const mappedId = TOKEN_TO_ID[normalizedText];
    const isUnknown = mappedId === undefined;
    const tokenId = isUnknown ? unkId : mappedId;
    const vocabToken = VOCAB[tokenId] ?? UNK_TOKEN;

    return {
      index,
      rawText,
      normalizedText,
      tokenId,
      vocabToken,
      isUnknown,
    };
  });

  return {
    inputText: text,
    tokens,
    tokenIds: tokens.map((t) => t.tokenId),
    truncatedCount,
  };
}

/**
 * Decodes an array of token IDs back into readable text, removing spaces
 * before standard punctuation (matching Raschka's SimpleTokenizerV2.decode).
 */
export function decodeTokenIds(tokenIds: readonly number[]): string {
  const parts: string[] = [];
  for (const id of tokenIds) {
    const token = VOCAB[id] ?? UNK_TOKEN;
    if (parts.length > 0 && PUNCTUATION_NO_LEADING_SPACE.test(token)) {
      parts[parts.length - 1] += token;
    } else {
      parts.push(token);
    }
  }
  return parts.join(" ");
}

// ---------------------------------------------------------------------------
// Stage 2: 4D Token + Positional Embeddings (Chapter 2)
// ---------------------------------------------------------------------------

/**
 * Looks up each token's 4D embedding vector and adds its 4D positional embedding:
 *   input_embedding[pos] = token_embedding[tokenId] + pos_embedding[pos]
 */
export function computeEmbeddings(
  tokenIds: readonly number[],
  includePositional: boolean = true
): EmbeddingBreakdown {
  const tokenEmbeddings: number[][] = [];
  const positionalEmbeddings: number[][] = [];
  const inputEmbeddings: number[][] = [];

  const zeroPos: number[] = new Array<number>(EMBEDDING_DIM).fill(0);

  for (let pos = 0; pos < tokenIds.length; pos++) {
    const id = tokenIds[pos];
    const tokenVec = [...(TOKEN_EMBEDDINGS[id] ?? TOKEN_EMBEDDINGS[0])];
    const posVec = includePositional
      ? [...POSITIONAL_EMBEDDINGS[pos % POSITIONAL_EMBEDDINGS.length]]
      : [...zeroPos];
    const combined = addVectors(tokenVec, posVec);

    tokenEmbeddings.push(tokenVec);
    positionalEmbeddings.push(posVec);
    inputEmbeddings.push(combined);
  }

  return {
    tokenEmbeddings,
    positionalEmbeddings,
    inputEmbeddings,
  };
}

// ---------------------------------------------------------------------------
// Stage 3: Scaled Dot-Product Self-Attention (Chapter 3)
// ---------------------------------------------------------------------------

/**
 * Runs single-head scaled dot-product self-attention on input embeddings X [seqLen, 4]:
 *   Q = X @ W_query
 *   K = X @ W_key
 *   V = X @ W_value
 *   rawScores = Q @ K^T
 *   scaledScores = rawScores / sqrt(d_k)        (here sqrt(4) = 2)
 *   maskedScores = upperTriangle(-Infinity)   (when causalMask === true)
 *   attentionWeights = softmax(maskedScores, dim=-1)
 *   contextVectors = attentionWeights @ V
 */
export function computeSelfAttention(
  inputEmbeddings: readonly (readonly number[])[],
  causalMask: boolean = true
): SelfAttentionResult {
  const scaleFactor = Math.sqrt(HEAD_DIM);

  if (inputEmbeddings.length === 0) {
    return {
      queries: [],
      keys: [],
      values: [],
      rawScores: [],
      scaleFactor,
      scaledScores: [],
      maskedScores: [],
      attentionWeights: [],
      contextVectors: [],
      causalMaskApplied: causalMask,
    };
  }

  const queries = matMul(inputEmbeddings, W_QUERY);
  const keys = matMul(inputEmbeddings, W_KEY);
  const values = matMul(inputEmbeddings, W_VALUE);

  const rawScores = matMul(queries, transpose(keys));
  const scaledScores = rawScores.map((row) =>
    row.map((score) => score / scaleFactor)
  );

  const seqLen = scaledScores.length;
  const maskedScores: number[][] = Array.from({ length: seqLen }, (_, i) =>
    Array.from({ length: seqLen }, (_, j) =>
      causalMask && j > i ? -Infinity : scaledScores[i][j]
    )
  );

  const attentionWeights = maskedScores.map((row) => softmaxRow(row));
  const contextVectors = matMul(attentionWeights, values);

  return {
    queries,
    keys,
    values,
    rawScores,
    scaleFactor,
    scaledScores,
    maskedScores,
    attentionWeights,
    contextVectors,
    causalMaskApplied: causalMask,
  };
}

// ---------------------------------------------------------------------------
// Stage 4: LM Head Logits, Temperature Scaling & Top-K Filtering (Chapter 5)
// ---------------------------------------------------------------------------

/**
 * Projects a single 4D context vector into raw vocabulary logits:
 *   logits = contextVector @ LM_HEAD_WEIGHTS
 */
export function computeLogits(contextVector: readonly number[]): number[] {
  if (contextVector.length !== HEAD_DIM) {
    throw new Error(
      `computeLogits expected ${HEAD_DIM}D vector, got ${contextVector.length}D`
    );
  }
  const [logits] = matMul([contextVector], LM_HEAD_WEIGHTS);
  return logits;
}

/**
 * Converts raw vocabulary logits into next-token probabilities using:
 * 1. Top-k filtering (sets logits outside the top-k to -Infinity)
 * 2. Temperature scaling (divides logits by temperature; temperature <= 0 uses greedy argmax)
 * 3. Softmax normalization across the kept vocabulary tokens
 */
export function computeNextTokenProbabilities(
  logits: readonly number[],
  options: { temperature?: number; topK?: number } = {}
): NextTokenDistribution {
  const rawTemp = options.temperature ?? 1.0;
  const temperature = Number.isFinite(rawTemp) ? Math.max(0, rawTemp) : 1.0;

  const rawTopK = options.topK ?? logits.length;
  const topK =
    logits.length === 0
      ? 0
      : Math.max(1, Math.min(logits.length, Math.floor(rawTopK)));

  if (logits.length === 0) {
    return {
      logits: [],
      scaledLogits: [],
      temperature,
      topK,
      probabilities: [],
      sortedProbabilities: [],
      topPrediction: null,
    };
  }

  // Determine the top-k token indices deterministically (tie-break by smaller tokenId).
  const rankedIndices = logits
    .map((logit, tokenId) => ({ logit, tokenId }))
    .sort((a, b) => {
      if (b.logit !== a.logit) {
        return b.logit - a.logit;
      }
      return a.tokenId - b.tokenId;
    });

  const keptIndexSet = new Set<number>(
    rankedIndices.slice(0, topK).map((entry) => entry.tokenId)
  );

  // Greedy decoding when temperature === 0: all probability mass goes to the top token.
  if (temperature === 0) {
    const winnerId = rankedIndices[0].tokenId;
    const scaledLogits = logits.map((l, idx) =>
      keptIndexSet.has(idx) ? l : -Infinity
    );
    const probabilities: TokenProbability[] = logits.map((logit, tokenId) => ({
      tokenId,
      token: VOCAB[tokenId] ?? UNK_TOKEN,
      logit,
      scaledLogit: scaledLogits[tokenId],
      maskedByTopK: !keptIndexSet.has(tokenId),
      probability: tokenId === winnerId ? 1 : 0,
    }));
    const sortedProbabilities = [...probabilities].sort((a, b) => {
      if (b.probability !== a.probability) {
        return b.probability - a.probability;
      }
      if (b.logit !== a.logit) {
        return b.logit - a.logit;
      }
      return a.tokenId - b.tokenId;
    });
    return {
      logits: [...logits],
      scaledLogits,
      temperature,
      topK,
      probabilities,
      sortedProbabilities,
      topPrediction: sortedProbabilities[0] ?? null,
    };
  }

  // Standard temperature scaling + top-k masking before softmax.
  const scaledLogits = logits.map((logit, tokenId) =>
    keptIndexSet.has(tokenId) ? logit / temperature : -Infinity
  );

  const probs = softmaxRow(scaledLogits);

  const probabilities: TokenProbability[] = logits.map((logit, tokenId) => ({
    tokenId,
    token: VOCAB[tokenId] ?? UNK_TOKEN,
    logit,
    scaledLogit: scaledLogits[tokenId],
    maskedByTopK: !keptIndexSet.has(tokenId),
    probability: probs[tokenId],
  }));

  const sortedProbabilities = [...probabilities].sort((a, b) => {
    if (b.probability !== a.probability) {
      return b.probability - a.probability;
    }
    if (b.logit !== a.logit) {
      return b.logit - a.logit;
    }
    return a.tokenId - b.tokenId;
  });

  return {
    logits: [...logits],
    scaledLogits,
    temperature,
    topK,
    probabilities,
    sortedProbabilities,
    topPrediction: sortedProbabilities[0] ?? null,
  };
}

/**
 * Deterministic next-token selection:
 * - Without `seed`: returns the highest-probability token (greedy argmax).
 * - With `seed`: performs reproducible cumulative sampling (Mulberry32 PRNG).
 */
export function selectNextToken(
  probabilities: readonly TokenProbability[],
  seed?: number
): TokenProbability | null {
  if (probabilities.length === 0) {
    return null;
  }

  if (seed === undefined) {
    let best = probabilities[0];
    for (let i = 1; i < probabilities.length; i++) {
      if (probabilities[i].probability > best.probability) {
        best = probabilities[i];
      }
    }
    return best;
  }

  // Mulberry32 deterministic 32-bit PRNG for reproducible sampling in UI demos.
  let t = (Math.floor(seed) >>> 0) + 0x6d2b79f5;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  const u = ((t ^ (t >>> 14)) >>> 0) / 4294967296;

  let cumulative = 0;
  for (const item of probabilities) {
    cumulative += item.probability;
    if (u <= cumulative && item.probability > 0) {
      return item;
    }
  }

  // Fallback to the highest-probability token if floating-point sum < 1.
  return probabilities.reduce((best, curr) =>
    curr.probability > best.probability ? curr : best
  );
}

// ---------------------------------------------------------------------------
// End-to-End Pipeline Orchestrator
// ---------------------------------------------------------------------------

/**
 * Executes the complete Transformer forward pass on raw input text:
 * Tokenization -> 4D Embeddings -> Scaled Dot-Product Self-Attention -> Next-Token Probabilities.
 */
export function runTransformerPipeline(
  text: string,
  options: TransformerOptions = {}
): TransformerPipelineResult {
  const resolvedOptions: Required<TransformerOptions> = {
    causalMask: options.causalMask ?? true,
    includePositional: options.includePositional ?? true,
    temperature: options.temperature ?? 1.0,
    topK: options.topK ?? VOCAB_SIZE,
    maxContextLength: options.maxContextLength ?? MAX_CONTEXT_LENGTH,
  };

  const tokenization = tokenizeText(text, resolvedOptions.maxContextLength);
  const embeddings = computeEmbeddings(
    tokenization.tokenIds,
    resolvedOptions.includePositional
  );
  const selfAttention = computeSelfAttention(
    embeddings.inputEmbeddings,
    resolvedOptions.causalMask
  );

  const lastContextVector =
    selfAttention.contextVectors.length > 0
      ? selfAttention.contextVectors[selfAttention.contextVectors.length - 1]
      : null;

  const nextToken = lastContextVector
    ? computeNextTokenProbabilities(computeLogits(lastContextVector), {
        temperature: resolvedOptions.temperature,
        topK: resolvedOptions.topK,
      })
    : null;

  return {
    tokenization,
    embeddings,
    selfAttention,
    nextToken,
    options: resolvedOptions,
  };
}
