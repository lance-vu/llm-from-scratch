"use client";

import { useState } from "react";
import { EMBEDDING_DIM_LABELS } from "@/lib/toyWeights";
import type {
  EmbeddingBreakdown,
  TokenizationResult,
} from "@/lib/transformer";

interface TokenizerStageProps {
  tokenization: TokenizationResult;
  embeddings: EmbeddingBreakdown;
  selectedTokenIndex: number;
  onSelectToken: (index: number) => void;
  includePositional: boolean;
  onTogglePositional: (enabled: boolean) => void;
}

const PYTORCH_SNIPPET = `# Chapter 2: Tokenization & 4D Embeddings
token_ids = tokenizer.encode(prompt)  # unknown words -> <|unk|> (id=0)

token_emb_layer = nn.Embedding(vocab_size=32, embedding_dim=4)
pos_emb_layer   = nn.Embedding(context_length=16, embedding_dim=4)

tok_embeds = token_emb_layer(token_ids)                # [seq_len, 4]
pos_embeds = pos_emb_layer(torch.arange(len(token_ids))) # [seq_len, 4]
input_embeds = tok_embeds + pos_embeds                 # [seq_len, 4]`;

function SignedVectorBar({
  label,
  value,
  maxAbs = 1.2,
}: {
  label: string;
  value: number;
  maxAbs?: number;
}) {
  const clampedPct = Math.min(100, (Math.abs(value) / maxAbs) * 100);
  const isPositive = value >= 0;

  return (
    <div className="grid grid-cols-[135px_1fr_54px] items-center gap-2 text-xs">
      <span className="truncate text-slate-600 dark:text-slate-300">
        {label}
      </span>
      <div className="relative h-3 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
        <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-300 dark:bg-slate-600" />
        <div
          className={`absolute top-0 bottom-0 rounded-full transition-all duration-200 ${
            isPositive
              ? "left-1/2 bg-emerald-500/85"
              : "right-1/2 bg-rose-500/85"
          }`}
          style={{ width: `${clampedPct / 2}%` }}
        />
      </div>
      <span className="text-right font-mono tabular-nums text-slate-700 dark:text-slate-200">
        {value >= 0 ? "+" : ""}
        {value.toFixed(2)}
      </span>
    </div>
  );
}

export default function TokenizerStage({
  tokenization,
  embeddings,
  selectedTokenIndex,
  onSelectToken,
  includePositional,
  onTogglePositional,
}: TokenizerStageProps) {
  const [showPyTorch, setShowPyTorch] = useState(false);

  const tokens = tokenization.tokens;
  const safeIndex =
    tokens.length === 0
      ? -1
      : Math.min(Math.max(0, selectedTokenIndex), tokens.length - 1);

  const selectedToken = safeIndex >= 0 ? tokens[safeIndex] : null;
  const tokVec =
    safeIndex >= 0 ? embeddings.tokenEmbeddings[safeIndex] : null;
  const posVec =
    safeIndex >= 0 ? embeddings.positionalEmbeddings[safeIndex] : null;
  const inputVec =
    safeIndex >= 0 ? embeddings.inputEmbeddings[safeIndex] : null;

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-semibold text-indigo-700 dark:bg-indigo-950/70 dark:text-indigo-300">
              Chapter 2
            </span>
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-50">
              1. Tokenize &amp; 4D Embeddings
            </h2>
          </div>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Text is split into tokens, mapped to vocabulary IDs, and turned into
            4-number vectors representing meaning plus word position.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onTogglePositional(!includePositional)}
            aria-pressed={includePositional}
            className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              includePositional
                ? "border-indigo-300 bg-indigo-50 text-indigo-700 dark:border-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
                : "border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
            }`}
          >
            Positional Emb: {includePositional ? "ON" : "OFF"}
          </button>

          <button
            type="button"
            onClick={() => setShowPyTorch((prev) => !prev)}
            aria-expanded={showPyTorch}
            className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
          >
            {showPyTorch ? "Hide PyTorch" : "PyTorch Code"}
          </button>
        </div>
      </div>

      {showPyTorch && (
        <pre className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-slate-100">
          <code>{PYTORCH_SNIPPET}</code>
        </pre>
      )}

      {tokenization.truncatedCount > 0 && (
        <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:border-amber-800/60 dark:bg-amber-950/40 dark:text-amber-300">
          Context window limit is 16 tokens — showing the most recent 16 tokens
          ({tokenization.truncatedCount} earlier token
          {tokenization.truncatedCount === 1 ? "" : "s"} trimmed).
        </div>
      )}

      {tokens.length === 0 ? (
        <div className="mt-4 rounded-xl border border-dashed border-slate-200 p-6 text-center text-sm text-slate-500 dark:border-slate-700 dark:text-slate-400">
          Type a sentence above to see its tokens and 4D embedding vectors.
        </div>
      ) : (
        <>
          <div className="mt-4">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span>
                Click any token chip to inspect its 4D embedding vector (
                {tokens.length} token{tokens.length === 1 ? "" : "s"})
              </span>
              <span className="font-mono">vocab_size = 32, d_model = 4</span>
            </div>

            <div className="flex flex-wrap gap-2">
              {tokens.map((tok) => {
                const isSelected = tok.index === safeIndex;
                return (
                  <button
                    key={`${tok.index}-${tok.rawText}`}
                    type="button"
                    onClick={() => onSelectToken(tok.index)}
                    className={`group flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-sm transition ${
                      isSelected
                        ? "border-indigo-500 bg-indigo-50 shadow-xs ring-2 ring-indigo-500/20 dark:border-indigo-400 dark:bg-indigo-950/70"
                        : tok.isUnknown
                          ? "border-amber-300 bg-amber-50/70 hover:border-amber-400 dark:border-amber-800 dark:bg-amber-950/30"
                          : "border-slate-200 bg-slate-50 hover:border-slate-300 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800/80 dark:hover:border-slate-600"
                    }`}
                  >
                    <span className="text-[11px] font-mono text-slate-400 dark:text-slate-500">
                      p{tok.index}
                    </span>
                    <span className="font-medium text-slate-900 dark:text-slate-100">
                      {tok.rawText}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[11px] ${
                        tok.isUnknown
                          ? "bg-amber-200/80 text-amber-900 dark:bg-amber-900/60 dark:text-amber-200"
                          : "bg-slate-200/80 text-slate-700 dark:bg-slate-700 dark:text-slate-200"
                      }`}
                    >
                      #{tok.tokenId}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {selectedToken && tokVec && posVec && inputVec && (
            <div className="mt-5 grid gap-4 lg:grid-cols-3">
              <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 dark:border-slate-800 dark:bg-slate-950/50">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-300">
                    Token Vector
                  </span>
                  <span className="rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-[11px] text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                    &quot;{selectedToken.vocabToken}&quot; (#{selectedToken.tokenId})
                  </span>
                </div>
                <div className="space-y-2">
                  {EMBEDDING_DIM_LABELS.map((label, dim) => (
                    <SignedVectorBar
                      key={label}
                      label={label}
                      value={tokVec[dim]}
                    />
                  ))}
                </div>
              </div>

              <div
                className={`rounded-xl border p-3.5 transition ${
                  includePositional
                    ? "border-slate-200 bg-slate-50/70 dark:border-slate-800 dark:bg-slate-950/50"
                    : "border-dashed border-slate-200 bg-slate-50/30 opacity-60 dark:border-slate-800 dark:bg-slate-950/20"
                }`}
              >
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-300">
                    + Positional Offset
                  </span>
                  <span className="rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-[11px] text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                    pos = {selectedToken.index}
                  </span>
                </div>
                <div className="space-y-2">
                  {EMBEDDING_DIM_LABELS.map((label, dim) => (
                    <SignedVectorBar
                      key={label}
                      label={label}
                      value={posVec[dim]}
                    />
                  ))}
                </div>
              </div>

              <div className="rounded-xl border border-indigo-200 bg-indigo-50/50 p-3.5 dark:border-indigo-900/70 dark:bg-indigo-950/30">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wide text-indigo-800 dark:text-indigo-300">
                    = Input Embedding X[{selectedToken.index}]
                  </span>
                  <span className="font-mono text-[11px] text-indigo-600 dark:text-indigo-400">
                    tok + pos
                  </span>
                </div>
                <div className="space-y-2">
                  {EMBEDDING_DIM_LABELS.map((label, dim) => (
                    <SignedVectorBar
                      key={label}
                      label={label}
                      value={inputVec[dim]}
                    />
                  ))}
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
