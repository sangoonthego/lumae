"use client";

import React from "react";
import type { QueryPrediction } from "@/lib/analysisTypes";
import { formatTimestamp } from "@/lib/analysisView";

interface AllCandidatesTabProps {
  prediction: QueryPrediction;
  activeWindowIndex: number;
  mode: "mock" | "real";
  onSelectWindow: (index: number, autoPlay?: boolean) => void;
}

export function AllCandidatesTab({
  prediction,
  activeWindowIndex,
  mode,
  onSelectWindow,
}: AllCandidatesTabProps) {
  const windows = prediction.windows;

  return (
    <div className="w-full bg-white rounded-3xl p-5 sm:p-6 border border-[#E5E7EB] shadow-xs flex flex-col gap-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2 border-b border-[#E5E7EB]">
        <div>
          <h3 className="text-base font-bold text-[#111111]">
            All Candidate Proposals ({windows.length})
          </h3>
          <p className="text-xs text-[#6B7280]">
            Ranking confidence is a model matching signal — not per-video accuracy or probability of correctness.
          </p>
        </div>
        <span className="text-xs font-mono text-[#6B7280] bg-[#F8F9FA] px-2.5 py-1 rounded-full border border-[#E5E7EB]">
          {mode === "mock" ? "Demo Data Mode • Schema 1.0" : "Live API v1 • MODEL_OUTPUT"}
        </span>
      </div>

      {windows.length === 0 ? (
        <div className="py-8 text-center text-sm text-[#6B7280]">
          No candidate proposals were returned for this query.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-[#E5E7EB] text-[#6B7280] font-semibold">
                <th className="py-2.5 px-3">Rank</th>
                <th className="py-2.5 px-3">Interval</th>
                <th className="py-2.5 px-3">Duration</th>
                <th className="py-2.5 px-3">Model Confidence</th>
                <th className="py-2.5 px-3">Provenance</th>
                <th className="py-2.5 px-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E5E7EB]/60">
              {windows.map((win, index) => {
                const isSelected = activeWindowIndex === index;
                const isTop = index === 0;
                const span = Math.max(0, win.end - win.start);

                return (
                  <tr
                    key={`${win.start}-${win.end}-${index}`}
                    onClick={() => onSelectWindow(index, true)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? "bg-[#FFF0F5] font-semibold" : "hover:bg-[#F8F9FA]"
                    }`}
                  >
                    <td className="py-3 px-3 font-mono font-bold text-[#111111]">
                      #{String(index + 1).padStart(2, "0")}
                    </td>
                    <td className="py-3 px-3 font-mono font-bold">
                      <span className={isTop ? "text-[#FE2C55]" : "text-[#111111]"}>
                        {formatTimestamp(win.start, true)} – {formatTimestamp(win.end, true)}
                      </span>
                    </td>
                    <td className="py-3 px-3 font-mono text-[#6B7280]">{span.toFixed(1)}s</td>
                    <td className="py-3 px-3 font-mono">
                      <span className="px-2 py-0.5 rounded-md bg-[#F3F4F6] text-[#4B5563] text-xs font-bold">
                        {win.confidence.toFixed(4)}
                      </span>
                    </td>
                    <td className="py-3 px-3 font-mono text-[11px] text-[#6B7280]">MODEL_OUTPUT</td>
                    <td className="py-3 px-3 text-right">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectWindow(index, true);
                        }}
                        className={`px-3 py-1 rounded-full text-xs font-bold cursor-pointer transition-all ${
                          isSelected
                            ? "bg-[#FE2C55] text-white shadow-xs"
                            : "bg-white text-[#111111] border border-[#E5E7EB] hover:border-[#111111]"
                        }`}
                      >
                        Play
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
