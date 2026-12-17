"use client";

import { useMemo, useState } from "react";
import AttentionStage from "@/components/AttentionStage";
import SamplingStage from "@/components/SamplingStage";
import TokenizerStage from "@/components/TokenizerStage";
import { UNK_TOKEN, VOCAB } from "@/lib/toyWeights";
import { runTransformerPipeline } from "@/lib/transformer";

const PRESET_PROMPTS = [
  "Your journey starts with one",
  "The cat sat on the",
  "I love to build AI",
  "Dream big and learn fast",
] as const;

const PUNCTUATION_TOKENS = new Set([".", ",", "!"]);

export default function Home() {
  const [prompt, setPrompt] = useState<string>("Your journey starts with one");
  const [selectedTokenIndex, setSelectedTokenIndex] = useState<number>(4);
  const [includePositional, setIncludePositional] = useState<boolean>(true);
  const [causalMask, setCausalMask] = useState<boolean>(true);
  const [temperature, setTemperature] = useState<number>(1.0);
  const [topK, setTopK] = useState<number>(5);
  const [showVocab, setShowVocab] = useState<boolean>(false);

  const pipeline = useMemo(
    () =>
      runTransformerPipeline(prompt, {
        causalMask,
        includePositional,
        temperature,
        topK,
      }),
    [prompt, causalMask, includePositional, temperature, topK]
  );

  const tokenCount = pipeline.tokenization.tokens.length;
  const safeSelectedIndex =
    tokenCount === 0
      ? 0
      : Math.min(Math.max(0, selectedTokenIndex), tokenCount - 1);

  const handlePromptChange = (nextPrompt: string) => {
    setPrompt(nextPrompt);
    const trimmed = nextPrompt.trim();
    if (!trimmed) {
      setSelectedTokenIndex(0);
    }
  };

  const handleSelectPreset = (preset: string) => {
    setPrompt(preset);
    const approxTokens = preset.trim().split(/\s+/).length;
    setSelectedTokenIndex(Math.max(0, approxTokens - 1));
  };

  const handleAppendToken = (nextWord: string) => {
    if (nextWord === UNK_TOKEN) return;
    setPrompt((prev) => {
      const trimmed = prev.trimEnd();
      if (!trimmed) return nextWord;
      return PUNCTUATION_TOKENS.has(nextWord)
        ? `${trimmed}${nextWord}`
        : `${trimmed} ${nextWord}`;
    });
    setSelectedTokenIndex(tokenCount);
  };

  return (
    <div className="min-h-screen bg-slate-50 font-sans text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <header className="border-b border-slate-200 bg-white/80 backdrop-blur-xs dark:border-slate-800 dark:bg-slate-900/80">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900 dark:text-slate-50 sm:text-2xl">
              LLM From Scratch — Interactive Visualizer
            </h1>
            <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-400 sm:text-sm">
              Explore tokenization, 4D embeddings, scaled dot-product
              self-attention, and sampling math step by step.
            </p>
          </div>
          <span className="inline-flex items-center rounded-full border border-slate-200 bg-slate-100 px-3 py-1 font-mono text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
            100% Client-Side Math
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-5xl space-y-6 px-4 py-6 sm:px-6">
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label
              htmlFor="prompt-input"
              className="text-sm font-semibold text-slate-800 dark:text-slate-100"
            >
              Input Prompt
            </label>
            <button
              type="button"
              onClick={() => setShowVocab((v) => !v)}
              aria-expanded={showVocab}
              className="text-xs font-medium text-indigo-600 hover:text-indigo-500 dark:text-indigo-400"
            >
              {showVocab ? "Hide 32-word Vocabulary" : "View 32-word Vocabulary"}
            </button>
          </div>

          <div className="mt-2 flex gap-2">
            <input
              id="prompt-input"
              type="text"
              value={prompt}
              onChange={(e) => handlePromptChange(e.target.value)}
              placeholder="Type words like: Your journey starts with one"
              className="w-full rounded-xl border border-slate-300 bg-slate-50 px-4 py-2.5 text-sm text-slate-900 outline-none transition focus:border-indigo-500 focus:bg-white focus:ring-2 focus:ring-indigo-500/20 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:focus:border-indigo-400 dark:focus:bg-slate-900"
            />
            <button
              type="button"
              onClick={() => handlePromptChange("")}
              className="shrink-0 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-600 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
            >
              Clear
            </button>
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-2">
            <span className="text-xs text-slate-500 dark:text-slate-400">
              Try a preset:
            </span>
            {PRESET_PROMPTS.map((preset) => (
              <button
                key={preset}
                type="button"
                onClick={() => handleSelectPreset(preset)}
                className={`rounded-full border px-3 py-1 text-xs transition ${
                  prompt === preset
                    ? "border-indigo-400 bg-indigo-50 font-medium text-indigo-700 dark:border-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
                    : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
                }`}
              >
                {preset}
              </button>
            ))}
          </div>

          {showVocab && (
            <div className="mt-3 rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/60">
              <div className="mb-1.5 text-[11px] font-medium text-slate-500 dark:text-slate-400">
                Supported vocabulary (words outside this list map to{" "}
                <span className="font-mono">&lt;|unk|&gt;</span>):
              </div>
              <div className="flex flex-wrap gap-1.5">
                {VOCAB.map((word, id) => (
                  <button
                    key={word}
                    type="button"
                    disabled={word === UNK_TOKEN}
                    onClick={() => handleAppendToken(word)}
                    className={`rounded-md border px-2 py-0.5 font-mono text-[11px] transition ${
                      word === UNK_TOKEN
                        ? "border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-950/50 dark:text-amber-300"
                        : "border-slate-200 bg-white text-slate-700 hover:border-indigo-300 hover:text-indigo-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
                    }`}
                  >
                    {id}:{word}
                  </button>
                ))}
              </div>
            </div>
          )}
        </section>

        <TokenizerStage
          tokenization={pipeline.tokenization}
          embeddings={pipeline.embeddings}
          selectedTokenIndex={safeSelectedIndex}
          onSelectToken={setSelectedTokenIndex}
          includePositional={includePositional}
          onTogglePositional={setIncludePositional}
        />

        <AttentionStage
          tokens={pipeline.tokenization.tokens}
          selfAttention={pipeline.selfAttention}
          selectedTokenIndex={safeSelectedIndex}
          onSelectToken={setSelectedTokenIndex}
          causalMask={causalMask}
          onToggleCausalMask={setCausalMask}
        />

        <SamplingStage
          tokens={pipeline.tokenization.tokens}
          nextToken={pipeline.nextToken}
          temperature={temperature}
          onChangeTemperature={setTemperature}
          topK={topK}
          onChangeTopK={setTopK}
          onAppendToken={handleAppendToken}
        />
      </main>
    </div>
  );
}
