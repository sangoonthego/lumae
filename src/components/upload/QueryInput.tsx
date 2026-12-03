"use client";

import React, { type ChangeEvent } from "react";
import { MAX_QUERY_CHARS, presets, type QueryIntent } from "@/lib/analysisTypes";

const QUERY_CHIPS: Array<{ id: string; label: string; text: string; intent: QueryIntent }> = [
  { id: "hook", label: "Hook / Opening", text: presets[0].query, intent: "hook_candidate" },
  { id: "demo", label: "Product Demo", text: presets[1].query, intent: "demo_moment" },
  { id: "result", label: "Result / Benefit", text: presets[2].query, intent: "benefit_moment" },
  { id: "custom-closeup", label: "Product close-up", text: "A close-up shot highlights the product packaging and label.", intent: "custom" },
];

const INTENT_LABELS: Array<{ value: QueryIntent; label: string }> = [
  { value: "demo_moment", label: "Demo moment" },
  { value: "benefit_moment", label: "Result / benefit" },
  { value: "hook_candidate", label: "Hook candidate" },
  { value: "custom", label: "Custom" },
];

interface QueryInputProps {
  query: string;
  intent: QueryIntent;
  selectedChipId: string | null;
  includePresets: boolean;
  onChange: (query: string) => void;
  onSelectChip: (chipId: string, text: string, intent: QueryIntent) => void;
  onChangeIntent: (intent: QueryIntent) => void;
  onToggleIncludePresets: (include: boolean) => void;
  disabled?: boolean;
}

export function QueryInput({
  query,
  intent,
  selectedChipId,
  includePresets,
  onChange,
  onSelectChip,
  onChangeIntent,
  onToggleIncludePresets,
  disabled = false,
}: QueryInputProps) {
  const handleTextChange = (e: ChangeEvent<HTMLTextAreaElement>) => {
    onChange(e.target.value.slice(0, MAX_QUERY_CHARS));
  };

  return (
    <div className="w-full flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label htmlFor="query-input" className="text-base sm:text-lg font-bold text-[#111111]">
          What moment are you looking for?
        </label>

        <div className="flex items-center gap-2 text-xs">
          <label htmlFor="query-intent" className="text-[#6B7280] font-medium">
            Intent:
          </label>
          <select
            id="query-intent"
            value={intent}
            disabled={disabled}
            onChange={(e) => onChangeIntent(e.target.value as QueryIntent)}
            className="rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1 text-xs font-semibold text-[#111111] focus:border-[#FE2C55] focus:outline-none"
          >
            {INTENT_LABELS.map((item) => (
              <option key={item.value} value={item.value}>
                {item.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="relative w-full rounded-2xl border border-[#E5E7EB] bg-white shadow-2xs focus-within:border-[#FE2C55] focus-within:ring-2 focus-within:ring-[#FE2C55]/20 transition-all">
        <textarea
          id="query-input"
          rows={2}
          value={query}
          disabled={disabled}
          onChange={handleTextChange}
          placeholder="e.g., The creator demonstrates how the product works."
          className="w-full px-4 sm:px-5 py-3.5 sm:py-4 text-sm sm:text-base text-[#111111] placeholder-[#9CA3AF] bg-transparent border-0 outline-none resize-none font-normal leading-relaxed disabled:opacity-50"
        />

        <div className="flex items-center justify-between px-4 pb-2.5 text-xs text-[#6B7280]">
          <label className="inline-flex items-center gap-2 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={includePresets}
              disabled={disabled}
              onChange={(e) => onToggleIncludePresets(e.target.checked)}
              className="accent-[#FE2C55]"
            />
            <span>Also evaluate standard Hook / Demo / Result interpretation presets</span>
          </label>
          <span className="font-mono text-[#9CA3AF] select-none">
            {query.length} / {MAX_QUERY_CHARS}
          </span>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2 pt-1">
        <span className="text-xs font-medium text-[#6B7280] mr-1">Example queries:</span>
        {QUERY_CHIPS.map((chip) => {
          const isSelected = selectedChipId === chip.id;
          return (
            <button
              key={chip.id}
              type="button"
              disabled={disabled}
              onClick={() => onSelectChip(chip.id, chip.text, chip.intent)}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-semibold transition-all duration-150 cursor-pointer disabled:opacity-50 ${
                isSelected
                  ? "bg-[#000000] text-white shadow-xs"
                  : "bg-[#FFEBEF] text-[#FE2C55] hover:bg-[#FFD9E2]"
              }`}
            >
              {isSelected ? (
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <polyline points="20 6 9 17 4 12" />
                </svg>
              ) : (
                <span className="w-1.5 h-1.5 rounded-full bg-[#FE2C55]" />
              )}
              <span>{chip.label}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
