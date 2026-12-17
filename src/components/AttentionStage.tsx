"use client";

import { useState } from "react";
import { EMBEDDING_DIM_LABELS } from "@/lib/toyWeights";
import type {
  SelfAttentionResult,
  TokenizedToken,
} from "@/lib/transformer";

interface AttentionStageProps {
  tokens: TokenizedToken[];
  selfAttention: SelfAttentionResult;
  selectedTokenIndex: number;
  onSelectToken: (index: number) => void;
  causalMask: boolean;
  onToggleCausalMask: (enabled: boolean) => void;
}

type AttentionViewMode = "weights" | "scores" | "qkv";

const PYTORCH_SNIPPET = `# Chapter 3: Scaled Dot-Product Self-Attention (d_k = 4, sqrt(d_k) = 2)
queries = x @ W_query   # [seq_len, 4]
keys    = x @ W_key     # [seq_len, 4]
values  = x @ W_value   # [seq_len, 4]

attn_scores = queries @ keys.T / (keys.shape[-1] ** 0.5)

if causal_mask:
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    attn_scores = attn_scores.masked_fill(mask, -torch.inf)

attn_weights = torch.softmax(attn_scores, dim=-1)
context_vecs = attn_weights @ values  # [seq_len, 4]`;

function formatVector(vec: readonly number[]): string {
  return `[${vec.map((v) => (v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2))).join(", ")}]`;
}

export default function AttentionStage({
  tokens,
  selfAttention,
  selectedTokenIndex,
  onSelectToken,
  causalMask,
  onToggleCausalMask,
}: AttentionStageProps) {
  const [showPyTorch, setShowPyTorch] = useState(false);
  const [viewMode, setViewMode] = useState<AttentionViewMode>("weights");

  const safeIndex =
    tokens.length === 0
      ? -1
      : Math.min(Math.max(0, selectedTokenIndex), tokens.length - 1);

  const selectedToken = safeIndex >= 0 ? tokens[safeIndex] : null;
  const selectedWeights =
    safeIndex >= 0 ? selfAttention.attentionWeights[safeIndex] : null;
  const selectedContext =
    safeIndex >= 0 ? selfAttention.contextVectors[safeIndex] : null;

  const topContributors =
    selectedWeights && tokens.length > 0
      ? selectedWeights
          .map((weight, j) => ({
            token: tokens[j],
            weight,
            isMasked: causalMask && j > safeIndex,
          }))
          .filter((item) => !item.isMasked && item.weight > 0)
          .sort((a, b) => b.weight - a.weight)
          .slice(0, 3)
      : [];

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center rounded-full bg-teal-50 px-2.5 py-0.5 text-xs font-semibold text-teal-700 dark:bg-teal-950/70 dark:text-teal-300">
              Chapter 3
            </span>
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-50">
              2. Scaled Dot-Product Self-Attention
            </h2>
          </div>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Every token asks a Query (Q) against all Keys (K), scales by{" "}
            <span className="font-mono text-xs">
              &radic;4 = {selfAttention.scaleFactor}
            </span>
            , applies softmax, and blends Value (V) vectors.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onToggleCausalMask(!causalMask)}
            aria-pressed={causalMask}
            className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              causalMask
                ? "border-teal-300 bg-teal-50 text-teal-800 dark:border-teal-700 dark:bg-teal-950/60 dark:text-teal-300"
                : "border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-700 dark:bg-amber-950/60 dark:text-amber-300"
            }`}
          >
            Causal Mask: {causalMask ? "ON (GPT)" : "OFF (Bidirectional)"}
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

      {tokens.length === 0 ? (
        <div className="mt-4 rounded-xl border border-dashed border-slate-200 p-6 text-center text-sm text-slate-500 dark:border-slate-700 dark:text-slate-400">
          Enter text above to compute attention scores and weights.
        </div>
      ) : (
        <>
          <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
            <div className="inline-flex rounded-xl border border-slate-200 bg-slate-100 p-0.5 dark:border-slate-800 dark:bg-slate-950">
              {(
                [
                  { id: "weights", label: "Attention Weights (%)" },
                  { id: "scores", label: "Scaled Scores (Q·Kᵀ / 2)" },
                  { id: "qkv", label: "Q · K · V Vectors" },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setViewMode(tab.id)}
                  className={`rounded-lg px-3 py-1 text-xs font-medium transition ${
                    viewMode === tab.id
                      ? "bg-white text-slate-900 shadow-xs dark:bg-slate-800 dark:text-slate-100"
                      : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <span className="text-xs text-slate-500 dark:text-slate-400">
              {causalMask
                ? "Future tokens (j > i) are masked to -∞ before softmax → 0%"
                : "Mask off: every token can peek at future tokens"}
            </span>
          </div>

          {viewMode === "qkv" && selectedToken && safeIndex >= 0 ? (
            <div className="mt-4 grid gap-3 md:grid-cols-3">
              {[
                {
                  title: `Query Q[${safeIndex}]`,
                  subtitle: "What this token is looking for",
                  vec: selfAttention.queries[safeIndex],
                  accent:
                    "border-indigo-200 bg-indigo-50/40 dark:border-indigo-900/60 dark:bg-indigo-950/30",
                },
                {
                  title: `Key K[${safeIndex}]`,
                  subtitle: "What this token advertises to others",
                  vec: selfAttention.keys[safeIndex],
                  accent:
                    "border-teal-200 bg-teal-50/40 dark:border-teal-900/60 dark:bg-teal-950/30",
                },
                {
                  title: `Value V[${safeIndex}]`,
                  subtitle: "Information passed when attended to",
                  vec: selfAttention.values[safeIndex],
                  accent:
                    "border-sky-200 bg-sky-50/40 dark:border-sky-900/60 dark:bg-sky-950/30",
                },
              ].map((card) => (
                <div
                  key={card.title}
                  className={`rounded-xl border p-3.5 ${card.accent}`}
                >
                  <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                    {card.title} — &quot;{selectedToken.rawText}&quot;
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
                    {card.subtitle}
                  </p>
                  <div className="mt-2.5 space-y-1">
                    {EMBEDDING_DIM_LABELS.map((dimLabel, d) => (
                      <div
                        key={dimLabel}
                        className="flex items-center justify-between text-xs"
                      >
                        <span className="text-slate-600 dark:text-slate-300">
                          {dimLabel}
                        </span>
                        <span className="font-mono tabular-nums text-slate-800 dark:text-slate-100">
                          {card.vec[d] >= 0 ? "+" : ""}
                          {card.vec[d].toFixed(3)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="mt-4 overflow-x-auto">
              <table className="w-full border-separate border-spacing-1 text-xs">
                <thead>
                  <tr>
                    <th className="px-2 py-1 text-left font-medium text-slate-500 dark:text-slate-400">
                      Query &darr; / Key &rarr;
                    </th>
                    {tokens.map((colTok) => (
                      <th
                        key={`col-${colTok.index}`}
                        className="min-w-[54px] px-1.5 py-1 text-center font-mono font-medium text-slate-600 dark:text-slate-300"
                      >
                        <div className="truncate max-w-[68px] mx-auto">
                          {colTok.rawText}
                        </div>
                        <div className="text-[10px] text-slate-400">
                          p{colTok.index}
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {tokens.map((rowTok, i) => {
                    const isSelectedRow = i === safeIndex;
                    return (
                      <tr key={`row-${rowTok.index}`}>
                        <td className="pr-2">
                          <button
                            type="button"
                            onClick={() => onSelectToken(i)}
                            className={`flex w-full items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-left transition ${
                              isSelectedRow
                                ? "border-teal-500 bg-teal-50 font-semibold text-teal-900 dark:border-teal-400 dark:bg-teal-950/70 dark:text-teal-100"
                                : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-800 dark:bg-slate-800/70 dark:text-slate-200"
                            }`}
                          >
                            <span className="truncate max-w-[84px]">
                              {rowTok.rawText}
                            </span>
                            <span className="font-mono text-[10px] text-slate-400">
                              p{i}
                            </span>
                          </button>
                        </td>
                        {tokens.map((_, j) => {
                          const isMasked = causalMask && j > i;
                          const weight = selfAttention.attentionWeights[i][j];
                          const maskedScore = selfAttention.maskedScores[i][j];

                          if (isMasked) {
                            return (
                              <td
                                key={`cell-${i}-${j}`}
                                title="Masked future token (-Infinity -> 0%)"
                                className="rounded-lg border border-dashed border-slate-200 bg-slate-100/70 px-1.5 py-2 text-center font-mono text-[11px] text-slate-400 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-600"
                              >
                                {viewMode === "scores" ? "-∞" : "—"}
                              </td>
                            );
                          }

                          if (viewMode === "scores") {
                            const intensity = Math.min(
                              0.55,
                              Math.abs(maskedScore) * 0.25
                            );
                            const bg =
                              maskedScore >= 0
                                ? `rgba(13, 148, 136, ${intensity})`
                                : `rgba(225, 29, 72, ${intensity})`;
                            return (
                              <td
                                key={`cell-${i}-${j}`}
                                onClick={() => onSelectToken(i)}
                                style={{ backgroundColor: bg }}
                                className={`cursor-pointer rounded-lg border px-1.5 py-2 text-center font-mono tabular-nums text-[11px] transition ${
                                  isSelectedRow
                                    ? "border-teal-400/70 dark:border-teal-500/50"
                                    : "border-slate-200/70 dark:border-slate-800"
                                } text-slate-900 dark:text-slate-100`}
                              >
                                {maskedScore.toFixed(2)}
                              </td>
                            );
                          }

                          const alpha = Math.max(0.06, Math.min(0.88, weight));
                          const highContrast = weight >= 0.48;
                          return (
                            <td
                              key={`cell-${i}-${j}`}
                              onClick={() => onSelectToken(i)}
                              style={{
                                backgroundColor: `rgba(13, 148, 136, ${alpha})`,
                              }}
                              title={`"${rowTok.rawText}" -> "${tokens[j].rawText}": ${(weight * 100).toFixed(1)}%`}
                              className={`cursor-pointer rounded-lg border px-1.5 py-2 text-center font-mono tabular-nums text-[11px] transition ${
                                isSelectedRow
                                  ? "border-teal-500 ring-1 ring-teal-500/30"
                                  : "border-slate-200/50 dark:border-slate-800"
                              } ${
                                highContrast
                                  ? "font-semibold text-white"
                                  : "text-slate-900 dark:text-slate-100"
                              }`}
                            >
                              {Math.round(weight * 100)}%
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {selectedToken && selectedContext && (
            <div className="mt-4 flex flex-col justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50/80 p-3.5 text-xs dark:border-slate-800 dark:bg-slate-950/60 sm:flex-row sm:items-center">
              <div className="text-slate-700 dark:text-slate-300">
                <span className="font-semibold text-slate-900 dark:text-slate-100">
                  &quot;{selectedToken.rawText}&quot; (p{selectedToken.index})
                </span>{" "}
                blends its top attended tokens:{" "}
                {topContributors.map((item, idx) => (
                  <span key={item.token.index}>
                    {idx > 0 ? ", " : ""}
                    <span className="font-medium text-teal-700 dark:text-teal-300">
                      &quot;{item.token.rawText}&quot; (
                      {Math.round(item.weight * 100)}%)
                    </span>
                  </span>
                ))}
              </div>
              <div className="shrink-0 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-[11px] text-slate-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200">
                Context[{selectedToken.index}] = {formatVector(selectedContext)}
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
