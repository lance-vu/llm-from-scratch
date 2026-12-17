"use client";

import { useState } from "react";
import { VOCAB_SIZE } from "@/lib/toyWeights";
import {
  selectNextToken,
  type NextTokenDistribution,
  type TokenizedToken,
} from "@/lib/transformer";

interface SamplingStageProps {
  tokens: TokenizedToken[];
  nextToken: NextTokenDistribution | null;
  temperature: number;
  onChangeTemperature: (value: number) => void;
  topK: number;
  onChangeTopK: (value: number) => void;
  onAppendToken: (token: string) => void;
}

const PYTORCH_SNIPPET = `# Chapter 5: Logits, Top-K Filtering, Temperature & Softmax
logits = context_vecs[-1] @ out_head  # [32] scores across vocab

# 1) Keep only the top-k highest logits
top_logits, _ = torch.topk(logits, top_k)
min_val = top_logits[-1]
logits = torch.where(logits < min_val, -torch.inf, logits)

# 2) Scale by temperature & convert to probabilities
if temperature == 0:
    next_id = torch.argmax(logits)
else:
    probs = torch.softmax(logits / temperature, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1)`;

function getTemperatureLabel(temp: number): {
  label: string;
  hint: string;
  badgeClass: string;
} {
  if (temp === 0) {
    return {
      label: "Greedy (Deterministic)",
      hint: "Always picks the #1 highest-logit token with 100% certainty.",
      badgeClass:
        "bg-slate-200 text-slate-800 dark:bg-slate-800 dark:text-slate-200",
    };
  }
  if (temp < 0.7) {
    return {
      label: "Focused / Confident",
      hint: "Sharpens differences so the top choices dominate.",
      badgeClass:
        "bg-sky-100 text-sky-800 dark:bg-sky-950/70 dark:text-sky-300",
    };
  }
  if (temp <= 1.2) {
    return {
      label: "Balanced",
      hint: "Uses raw logits directly (T = 1.0 leaves scores unscaled).",
      badgeClass:
        "bg-emerald-100 text-emerald-800 dark:bg-emerald-950/70 dark:text-emerald-300",
    };
  }
  return {
    label: "Creative / Flat",
    hint: "Flattens scores so lower-ranked words get a real chance.",
    badgeClass:
      "bg-amber-100 text-amber-800 dark:bg-amber-950/70 dark:text-amber-300",
  };
}

export default function SamplingStage({
  tokens,
  nextToken,
  temperature,
  onChangeTemperature,
  topK,
  onChangeTopK,
  onAppendToken,
}: SamplingStageProps) {
  const [showPyTorch, setShowPyTorch] = useState(false);
  const [showMasked, setShowMasked] = useState(false);
  const [sampleCounter, setSampleCounter] = useState(1);
  const [lastSampled, setLastSampled] = useState<string | null>(null);

  const tempMeta = getTemperatureLabel(temperature);
  const lastToken = tokens.length > 0 ? tokens[tokens.length - 1] : null;

  const displayedCandidates = nextToken
    ? showMasked
      ? nextToken.sortedProbabilities.slice(0, 12)
      : nextToken.sortedProbabilities
          .filter((item) => !item.maskedByTopK)
          .slice(0, 10)
    : [];

  const handleGreedyAppend = () => {
    if (!nextToken?.topPrediction) return;
    setLastSampled(null);
    onAppendToken(nextToken.topPrediction.token);
  };

  const handleRandomSample = () => {
    if (!nextToken) return;
    const picked = selectNextToken(
      nextToken.probabilities,
      sampleCounter * 7919 + tokens.length * 101
    );
    setSampleCounter((c) => c + 1);
    if (picked) {
      setLastSampled(picked.token);
      onAppendToken(picked.token);
    }
  };

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-700 dark:bg-amber-950/70 dark:text-amber-300">
              Chapter 5
            </span>
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-50">
              3. Temperature, Top-K &amp; Next-Token Probabilities
            </h2>
          </div>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            The final token&apos;s context vector is projected to 32 vocabulary
            logits, filtered by Top-K, scaled by Temperature, and normalized
            with softmax.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setShowPyTorch((prev) => !prev)}
          aria-expanded={showPyTorch}
          className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
        >
          {showPyTorch ? "Hide PyTorch" : "PyTorch Code"}
        </button>
      </div>

      {showPyTorch && (
        <pre className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-slate-100">
          <code>{PYTORCH_SNIPPET}</code>
        </pre>
      )}

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-950/50">
          <div className="flex items-center justify-between gap-2">
            <label
              htmlFor="temperature-slider"
              className="text-xs font-semibold uppercase tracking-wide text-slate-700 dark:text-slate-200"
            >
              Temperature
            </label>
            <div className="flex items-center gap-2">
              <span
                className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${tempMeta.badgeClass}`}
              >
                {tempMeta.label}
              </span>
              <span className="font-mono text-sm font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                {temperature.toFixed(2)}
              </span>
            </div>
          </div>

          <input
            id="temperature-slider"
            type="range"
            min={0}
            max={2.5}
            step={0.05}
            value={temperature}
            onChange={(e) => onChangeTemperature(Number(e.target.value))}
            className="mt-3 w-full accent-amber-600 cursor-pointer"
          />

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] text-slate-500 dark:text-slate-400">
              {tempMeta.hint}
            </span>
            <div className="flex gap-1">
              {[0, 0.3, 1.0, 2.0].map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => onChangeTemperature(preset)}
                  className={`rounded border px-1.5 py-0.5 font-mono text-[11px] transition ${
                    Math.abs(temperature - preset) < 0.01
                      ? "border-amber-400 bg-amber-100 text-amber-900 dark:border-amber-600 dark:bg-amber-950 dark:text-amber-200"
                      : "border-slate-200 bg-white text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
                  }`}
                >
                  {preset}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-950/50">
          <div className="flex items-center justify-between gap-2">
            <label
              htmlFor="topk-slider"
              className="text-xs font-semibold uppercase tracking-wide text-slate-700 dark:text-slate-200"
            >
              Top-K Cutoff
            </label>
            <span className="font-mono text-sm font-semibold tabular-nums text-slate-900 dark:text-slate-100">
              k = {topK} / {VOCAB_SIZE}
            </span>
          </div>

          <input
            id="topk-slider"
            type="range"
            min={1}
            max={VOCAB_SIZE}
            step={1}
            value={topK}
            onChange={(e) => onChangeTopK(Number(e.target.value))}
            className="mt-3 w-full accent-indigo-600 cursor-pointer"
          />

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] text-slate-500 dark:text-slate-400">
              Only the top {topK} highest-logit word{topK === 1 ? "" : "s"}{" "}
              remain; all others get 0%.
            </span>
            <div className="flex gap-1">
              {[1, 3, 5, 10, VOCAB_SIZE].map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => onChangeTopK(preset)}
                  className={`rounded border px-1.5 py-0.5 font-mono text-[11px] transition ${
                    topK === preset
                      ? "border-indigo-400 bg-indigo-100 text-indigo-900 dark:border-indigo-600 dark:bg-indigo-950 dark:text-indigo-200"
                      : "border-slate-200 bg-white text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
                  }`}
                >
                  {preset === VOCAB_SIZE ? "All" : preset}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {!nextToken || !lastToken ? (
        <div className="mt-4 rounded-xl border border-dashed border-slate-200 p-6 text-center text-sm text-slate-500 dark:border-slate-700 dark:text-slate-400">
          Enter at least one token above to predict the next token.
        </div>
      ) : (
        <div className="mt-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs text-slate-600 dark:text-slate-400">
              Predicting what comes after{" "}
              <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono font-semibold text-slate-900 dark:bg-slate-800 dark:text-slate-100">
                &quot;{lastToken.rawText}&quot; (p{lastToken.index})
              </span>
              {lastSampled && (
                <span className="ml-2 text-emerald-700 dark:text-emerald-300">
                  Sampled: &quot;{lastSampled}&quot;
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {topK < VOCAB_SIZE && (
                <button
                  type="button"
                  onClick={() => setShowMasked((prev) => !prev)}
                  className="rounded-lg border border-slate-200 px-2.5 py-1 text-xs text-slate-600 transition hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                >
                  {showMasked ? "Hide Masked (0%)" : "Show Masked Tokens"}
                </button>
              )}

              <button
                type="button"
                onClick={handleGreedyAppend}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 shadow-2xs transition hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:bg-slate-700"
              >
                Append Top (&quot;{nextToken.topPrediction?.token}&quot;)
              </button>

              <button
                type="button"
                onClick={handleRandomSample}
                className="rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-semibold text-white shadow-2xs transition hover:bg-amber-500 active:scale-[0.99]"
              >
                Sample &amp; Append &rarr;
              </button>
            </div>
          </div>

          <div className="space-y-2">
            {displayedCandidates.map((item, rank) => {
              const pct = item.probability * 100;
              const isTop = rank === 0 && !item.maskedByTopK;

              return (
                <button
                  key={item.tokenId}
                  type="button"
                  disabled={item.maskedByTopK}
                  onClick={() => {
                    setLastSampled(null);
                    onAppendToken(item.token);
                  }}
                  title={
                    item.maskedByTopK
                      ? "Excluded by Top-K filter"
                      : `Click to append "${item.token}" to your prompt`
                  }
                  className={`grid w-full grid-cols-[120px_1fr_130px] items-center gap-3 rounded-xl border px-3 py-2 text-left text-xs transition ${
                    item.maskedByTopK
                      ? "cursor-not-allowed border-dashed border-slate-200 bg-slate-50/40 opacity-50 dark:border-slate-800 dark:bg-slate-950/30"
                      : isTop
                        ? "border-amber-300 bg-amber-50/60 hover:bg-amber-50 dark:border-amber-800/80 dark:bg-amber-950/30 dark:hover:bg-amber-950/50"
                        : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50 dark:border-slate-800 dark:bg-slate-900 dark:hover:bg-slate-800/70"
                  }`}
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="w-4 font-mono text-[11px] text-slate-400">
                      {rank + 1}.
                    </span>
                    <span className="truncate font-mono font-semibold text-slate-900 dark:text-slate-100">
                      {item.token}
                    </span>
                    <span className="font-mono text-[10px] text-slate-400">
                      #{item.tokenId}
                    </span>
                  </div>

                  <div className="relative h-4 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div
                      className={`h-full rounded-full transition-all duration-200 ${
                        item.maskedByTopK
                          ? "bg-slate-300 dark:bg-slate-700"
                          : isTop
                            ? "bg-amber-500"
                            : "bg-indigo-500/80"
                      }`}
                      style={{ width: `${Math.max(item.probability > 0 ? 1.5 : 0, pct)}%` }}
                    />
                  </div>

                  <div className="flex items-center justify-end gap-2 font-mono tabular-nums">
                    <span className="text-[11px] text-slate-500 dark:text-slate-400">
                      {item.maskedByTopK
                        ? "masked"
                        : `z=${item.logit.toFixed(2)}`}
                    </span>
                    <span
                      className={`w-14 text-right font-semibold ${
                        item.maskedByTopK
                          ? "text-slate-400"
                          : "text-slate-900 dark:text-slate-100"
                      }`}
                    >
                      {pct.toFixed(1)}%
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
