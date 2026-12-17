/**
 * Deterministic toy model weights and vocabulary for the interactive LLM visualizer.
 *
 * Pedagogical anchor: Sebastian Raschka's "Build a Large Language Model (From Scratch)"
 * - Chapter 2: Vocabulary, `<|unk|>` handling, token embeddings, positional embeddings
 * - Chapter 3: Single-head self-attention projection matrices (W_query, W_key, W_value)
 * - Chapter 5: Output projection head (LM head) mapping context vectors to vocabulary logits
 *
 * All numbers are fixed, deterministic constants with `d_model = 4` so learners can
 * inspect every vector and verify matrix multiplication by hand (sqrt(d_k) = sqrt(4) = 2).
 */

export const UNK_TOKEN = "<|unk|>" as const;

export const EMBEDDING_DIM = 4 as const;
export const HEAD_DIM = 4 as const;
export const MAX_CONTEXT_LENGTH = 16 as const;

export type Vector4D = readonly [number, number, number, number];
export type Matrix4x4 = readonly [Vector4D, Vector4D, Vector4D, Vector4D];

/**
 * Human-readable labels for the 4 embedding dimensions to help learners build intuition
 * about how embeddings encode semantic features.
 */
export const EMBEDDING_DIM_LABELS: readonly [string, string, string, string] = [
  "Entity / Noun",
  "Action / Verb",
  "Modifier / Scale",
  "Connector / Grammar",
] as const;

/**
 * 32-token toy vocabulary covering Raschka's Chapter 3 example
 * ("Your journey starts with one step") and simple everyday sentences.
 * Token ID equals array index (0..31).
 */
export const VOCAB: readonly string[] = [
  UNK_TOKEN, // 0
  "your", // 1
  "journey", // 2
  "starts", // 3
  "with", // 4
  "one", // 5
  "step", // 6
  "the", // 7
  "cat", // 8
  "dog", // 9
  "sat", // 10
  "ran", // 11
  "on", // 12
  "mat", // 13
  "park", // 14
  "and", // 15
  "i", // 16
  "love", // 17
  "build", // 18
  "code", // 19
  "ai", // 20
  "models", // 21
  "learn", // 22
  "fast", // 23
  "dream", // 24
  "big", // 25
  "in", // 26
  "a", // 27
  "to", // 28
  ".", // 29
  ",", // 30
  "!", // 31
] as const;

export const VOCAB_SIZE = VOCAB.length;

/**
 * Lookup map from normalized (lowercase) token string to integer token ID.
 */
export const TOKEN_TO_ID: Readonly<Record<string, number>> = Object.fromEntries(
  VOCAB.map((token, index) => [token, index])
);

/**
 * 4D token embedding table of shape [VOCAB_SIZE, EMBEDDING_DIM] (32 x 4).
 *
 * Each row corresponds to the token at the same index in `VOCAB`.
 * Values are structured along the 4 semantic axes:
 * [Entity/Noun, Action/Verb, Modifier/Scale, Connector/Grammar].
 */
export const TOKEN_EMBEDDINGS: readonly Vector4D[] = [
  [0.0, 0.0, 0.0, -0.5], // 0: <|unk|>
  [0.2, 0.05, 0.75, 0.35], // 1: your
  [0.85, 0.25, 0.15, -0.1], // 2: journey
  [0.15, 0.9, 0.1, 0.05], // 3: starts
  [0.05, 0.15, 0.1, 0.85], // 4: with
  [0.15, 0.05, 0.9, 0.2], // 5: one
  [0.75, 0.35, 0.2, -0.05], // 6: step
  [0.1, 0.0, 0.6, 0.7], // 7: the
  [0.95, 0.1, 0.1, -0.2], // 8: cat
  [0.92, 0.18, 0.12, -0.18], // 9: dog
  [0.1, 0.85, -0.1, 0.15], // 10: sat
  [0.12, 0.95, 0.3, -0.05], // 11: ran
  [0.05, 0.1, 0.05, 0.9], // 12: on
  [0.88, -0.1, 0.05, 0.15], // 13: mat
  [0.86, 0.05, 0.2, 0.1], // 14: park
  [0.0, 0.1, 0.05, 0.95], // 15: and
  [0.7, 0.2, 0.1, 0.35], // 16: i
  [0.15, 0.82, 0.45, 0.05], // 17: love
  [0.2, 0.88, 0.25, -0.05], // 18: build
  [0.82, 0.3, 0.15, -0.1], // 19: code
  [0.9, 0.2, 0.35, -0.15], // 20: ai
  [0.88, 0.15, 0.25, -0.1], // 21: models
  [0.18, 0.86, 0.3, 0.0], // 22: learn
  [0.05, 0.35, 0.88, -0.1], // 23: fast
  [0.72, 0.48, 0.35, -0.05], // 24: dream
  [0.1, 0.1, 0.92, 0.05], // 25: big
  [0.05, 0.05, 0.1, 0.88], // 26: in
  [0.1, 0.0, 0.55, 0.72], // 27: a
  [0.05, 0.2, 0.05, 0.86], // 28: to
  [-0.2, -0.1, 0.0, 0.95], // 29: .
  [-0.1, 0.0, 0.05, 0.92], // 30: ,
  [-0.15, 0.15, 0.5, 0.8], // 31: !
] as const;

/**
 * 4D positional embedding table of shape [MAX_CONTEXT_LENGTH, EMBEDDING_DIM] (16 x 4).
 *
 * Uses gentle, deterministic sinusoidal-inspired offsets so token order matters
 * (e.g., "cat sat" vs "sat cat") without drowning out token meaning.
 */
export const POSITIONAL_EMBEDDINGS: readonly Vector4D[] = [
  [0.0, 0.12, 0.0, 0.12], // pos 0
  [0.1, 0.06, 0.05, 0.11], // pos 1
  [0.11, -0.05, 0.1, 0.07], // pos 2
  [0.02, -0.12, 0.12, 0.0], // pos 3
  [-0.09, -0.08, 0.1, -0.07], // pos 4
  [-0.12, 0.03, 0.05, -0.11], // pos 5
  [-0.03, 0.11, 0.0, -0.12], // pos 6
  [0.08, 0.09, -0.05, -0.09], // pos 7
  [0.12, -0.02, -0.1, -0.02], // pos 8
  [0.05, -0.11, -0.12, 0.05], // pos 9
  [-0.07, -0.1, -0.1, 0.1], // pos 10
  [-0.12, 0.0, -0.05, 0.12], // pos 11
  [-0.06, 0.1, 0.0, 0.09], // pos 12
  [0.05, 0.11, 0.05, 0.03], // pos 13
  [0.12, 0.02, 0.1, -0.05], // pos 14
  [0.07, -0.09, 0.12, -0.1], // pos 15
] as const;

/**
 * Self-attention projection matrices (Chapter 3):
 * Each is shape [EMBEDDING_DIM, HEAD_DIM] = [4, 4].
 * Given input matrix X of shape [seqLen, 4]:
 *   Q = X @ W_query
 *   K = X @ W_key
 *   V = X @ W_value
 */
export const W_QUERY: Matrix4x4 = [
  [0.85, 0.4, 0.25, -0.15],
  [0.3, 0.75, 0.2, 0.35],
  [0.45, 0.15, 0.8, 0.1],
  [-0.2, 0.35, 0.15, 0.85],
] as const;

export const W_KEY: Matrix4x4 = [
  [0.8, 0.25, 0.35, -0.1],
  [0.35, 0.85, 0.15, 0.25],
  [0.2, 0.1, 0.85, 0.2],
  [-0.15, 0.3, 0.25, 0.8],
] as const;

export const W_VALUE: Matrix4x4 = [
  [0.9, -0.1, 0.15, 0.05],
  [0.1, 0.9, 0.1, -0.05],
  [0.2, 0.05, 0.85, 0.1],
  [-0.05, 0.15, 0.1, 0.9],
] as const;

/**
 * Output projection head ("LM head") weights of shape [HEAD_DIM, VOCAB_SIZE] (4 x 32).
 *
 * Mirrors PyTorch's `out_head = nn.Linear(emb_dim, vocab_size, bias=False)` from Chapter 4/5:
 *   logits = context_vec @ LM_HEAD_WEIGHTS
 *
 * Columns are tuned along the 4 context dimensions so coherent continuations
 * (nouns after modifiers/prepositions, verbs after nouns, punctuation after clauses)
 * naturally earn higher logits.
 */
export const LM_HEAD_WEIGHTS: readonly [
  readonly number[],
  readonly number[],
  readonly number[],
  readonly number[],
] = [
  // Dim 0 (Entity / Noun) -> favours verbs/connectors as next tokens, penalizes <|unk|>
  [
    -2.0, // <|unk|>
    0.1, // your
    0.65, // journey
    1.25, // starts
    0.55, // with
    0.2, // one
    0.95, // step
    0.35, // the
    0.45, // cat
    0.4, // dog
    1.2, // sat
    1.15, // ran
    0.7, // on
    0.55, // mat
    0.5, // park
    0.85, // and
    0.15, // i
    0.85, // love
    0.9, // build
    0.6, // code
    0.55, // ai
    0.75, // models
    0.8, // learn
    0.5, // fast
    0.65, // dream
    0.3, // big
    0.6, // in
    0.25, // a
    0.55, // to
    0.9, // .
    0.6, // ,
    0.7, // !
  ],
  // Dim 1 (Action / Verb) -> favours objects, adverbs, prepositions after verbs
  [
    -2.0, // <|unk|>
    0.35, // your
    0.3, // journey
    -0.25, // starts
    1.15, // with
    0.65, // one
    0.5, // step
    0.95, // the
    0.4, // cat
    0.35, // dog
    -0.3, // sat
    -0.2, // ran
    1.25, // on
    0.45, // mat
    0.5, // park
    0.45, // and
    0.1, // i
    -0.1, // love
    0.5, // build
    1.05, // code
    1.1, // ai
    1.15, // models
    0.45, // learn
    1.1, // fast
    0.55, // dream
    0.85, // big
    1.0, // in
    0.8, // a
    1.05, // to
    0.35, // .
    0.3, // ,
    0.45, // !
  ],
  // Dim 2 (Modifier / Scale) -> strongly favours nouns/entities after determiners & adjectives
  [
    -2.0, // <|unk|>
    -0.2, // your
    1.25, // journey
    0.15, // starts
    -0.1, // with
    0.1, // one
    1.35, // step
    -0.35, // the
    1.3, // cat
    1.2, // dog
    0.1, // sat
    0.15, // ran
    -0.1, // on
    1.15, // mat
    1.1, // park
    -0.1, // and
    0.0, // i
    0.2, // love
    0.25, // build
    0.95, // code
    1.05, // ai
    1.15, // models
    0.2, // learn
    0.45, // fast
    1.1, // dream
    0.35, // big
    -0.15, // in
    -0.3, // a
    -0.1, // to
    0.2, // .
    0.1, // ,
    0.4, // !
  ],
  // Dim 3 (Connector / Grammar) -> favours determiners, nouns, or sentence endings
  [
    -2.0, // <|unk|>
    0.65, // your
    0.75, // journey
    0.1, // starts
    -0.25, // with
    0.9, // one
    0.85, // step
    1.35, // the
    0.8, // cat
    0.75, // dog
    0.15, // sat
    0.1, // ran
    -0.2, // on
    0.95, // mat
    0.9, // park
    -0.25, // and
    0.65, // i
    0.25, // love
    0.55, // build
    0.7, // code
    0.8, // ai
    0.75, // models
    0.5, // learn
    0.35, // fast
    0.6, // dream
    0.55, // big
    -0.15, // in
    1.1, // a
    -0.1, // to
    0.75, // .
    0.45, // ,
    0.6, // !
  ],
] as const;

export const TOY_MODEL_CONFIG = {
  vocabSize: VOCAB_SIZE,
  embeddingDim: EMBEDDING_DIM,
  headDim: HEAD_DIM,
  maxContextLength: MAX_CONTEXT_LENGTH,
  unkToken: UNK_TOKEN,
} as const;
