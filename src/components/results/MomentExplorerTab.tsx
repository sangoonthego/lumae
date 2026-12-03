"use client";

import React from "react";
import type { LumaeInterpretation, QueryPrediction } from "@/lib/analysisTypes";
import { formatTimestamp } from "@/lib/analysisView";

interface MomentExplorerTabProps {
  videoUrl: string;
  durationSeconds: number;
  prediction: QueryPrediction;
  activeWindowIndex: number;
  interpretation: LumaeInterpretation;
  onSeekTo: (seconds: number) => void;
  onSelectWindow: (index: number, autoPlay?: boolean) => void;
}

export function MomentExplorerTab({
  videoUrl,
  durationSeconds,
  prediction,
  activeWindowIndex,
  interpretation,
  onSeekTo,
  onSelectWindow,
}: MomentExplorerTabProps) {
  const activeWindow = prediction.windows[activeWindowIndex] ?? prediction.windows[0] ?? null;
  const top3 = prediction.windows.slice(0, 3);

  const jumpMarkers = activeWindow
    ? [
        {
          id: "before",
          label: "Before",
          sublabel: "Lead-in context",
          time: Math.max(0, activeWindow.start - 1.5),
          highlight: false,
        },
        {
          id: "inside",
          label: activeWindowIndex === 0 ? "Inside (Top match)" : `Inside (Candidate #${activeWindowIndex + 1})`,
          sublabel: "Midpoint of selected interval",
          time: Math.min(durationSeconds, (activeWindow.start + activeWindow.end) / 2),
          highlight: true,
        },
        {
          id: "after",
          label: "After",
          sublabel: "Follow-through context",
          time: Math.min(durationSeconds, activeWindow.end + 1.5),
          highlight: false,
        },
      ]
    : [];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      <div className="lg:col-span-7 flex flex-col gap-5">
        {/* Contextual Video Frame Jump Cards (uses actual uploaded video src, never fabricated perfume images) */}
        {jumpMarkers.length > 0 ? (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            {jumpMarkers.map((marker) => (
              <button
                key={marker.id}
                type="button"
                onClick={() => onSeekTo(marker.time)}
                className={`text-left bg-white rounded-2xl p-2.5 transition-all duration-200 cursor-pointer group flex flex-col focus:outline-none focus:ring-2 focus:ring-[#FE2C55] ${
                  marker.highlight
                    ? "border-2 border-[#FE2C55] shadow-sm hover:shadow-md ring-2 ring-[#FE2C55]/20"
                    : "border border-[#E5E7EB] hover:border-[#111111]/30 hover:shadow-xs"
                }`}
              >
                <div className="relative aspect-[4/3] w-full rounded-xl overflow-hidden bg-black mb-2.5">
                  <video
                    src={`${videoUrl}#t=${marker.time.toFixed(1)}`}
                    muted
                    playsInline
                    preload="metadata"
                    aria-hidden="true"
                    className="w-full h-full object-cover pointer-events-none"
                  />
                  <span className="absolute bottom-1.5 right-1.5 bg-black/75 backdrop-blur-xs text-white text-[10px] font-mono px-1.5 py-0.5 rounded-sm">
                    {formatTimestamp(marker.time, true)}
                  </span>
                </div>

                <div className="flex flex-col px-1 pb-1">
                  <span className={`text-xs font-bold leading-tight ${marker.highlight ? "text-[#FE2C55]" : "text-[#111111]"}`}>
                    {marker.label}
                  </span>
                  <span className="text-[11px] text-[#6B7280] mt-0.5">{marker.sublabel}</span>
                </div>
              </button>
            ))}
          </div>
        ) : (
          <div className="bg-[#F8F9FA] rounded-2xl p-6 border border-[#E5E7EB] text-sm text-[#6B7280]">
            No temporal windows were predicted for this query. Try refining your description or inspecting another query tab.
          </div>
        )}

        {/* Lumae Interpretation with Explicit Provenance Badges */}
        <div className="bg-white rounded-3xl p-5 border border-[#E5E7EB] shadow-xs flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm sm:text-base font-bold text-[#111111]">Lumae Interpretation</h3>
            <span className="text-[11px] text-[#6B7280]">Provenance-labeled product summary</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            {/* Hook Candidate — HEURISTIC & nullable */}
            <div className="p-3 rounded-2xl bg-[#F8F9FA] border border-[#E5E7EB]/70 flex flex-col gap-1">
              <div className="flex items-center justify-between gap-2">
                <span className="font-bold text-[#111111]">Hook Candidate</span>
                <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-[#FEF3C7] text-[#92400E]">
                  {interpretation.hook.provenance}
                </span>
              </div>
              {interpretation.hook.status === "detected" && interpretation.hook.candidate ? (
                <button
                  type="button"
                  onClick={() => onSeekTo(interpretation.hook.candidate!.start)}
                  className="text-left font-mono font-bold text-[#FE2C55] hover:underline cursor-pointer"
                >
                  {formatTimestamp(interpretation.hook.candidate.start, true)} –{" "}
                  {formatTimestamp(interpretation.hook.candidate.end, true)} (conf{" "}
                  {interpretation.hook.candidate.confidence.toFixed(3)})
                </button>
              ) : (
                <span className="text-[#6B7280]">Not confidently detected</span>
              )}
            </div>

            {/* Demo Moment — MODEL_OUTPUT */}
            <div className="p-3 rounded-2xl bg-[#F8F9FA] border border-[#E5E7EB]/70 flex flex-col gap-1">
              <div className="flex items-center justify-between gap-2">
                <span className="font-bold text-[#111111]">Demo Moment</span>
                <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-[#FFEBEF] text-[#FE2C55]">
                  MODEL_OUTPUT
                </span>
              </div>
              {interpretation.demoMoment ? (
                <button
                  type="button"
                  onClick={() => onSeekTo(interpretation.demoMoment!.start)}
                  className="text-left font-mono font-bold text-[#111111] hover:text-[#FE2C55] cursor-pointer"
                >
                  {formatTimestamp(interpretation.demoMoment.start, true)} –{" "}
                  {formatTimestamp(interpretation.demoMoment.end, true)}
                  {interpretation.demoMoment.confidence !== undefined
                    ? ` (conf ${interpretation.demoMoment.confidence.toFixed(3)})`
                    : ""}
                </button>
              ) : (
                <span className="text-[#6B7280]">None returned</span>
              )}
            </div>

            {/* Result / Benefit Moment — MODEL_OUTPUT */}
            <div className="p-3 rounded-2xl bg-[#F8F9FA] border border-[#E5E7EB]/70 flex flex-col gap-1">
              <div className="flex items-center justify-between gap-2">
                <span className="font-bold text-[#111111]">Result Moment</span>
                <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-[#FFEBEF] text-[#FE2C55]">
                  MODEL_OUTPUT
                </span>
              </div>
              {interpretation.resultMoment ? (
                <button
                  type="button"
                  onClick={() => onSeekTo(interpretation.resultMoment!.start)}
                  className="text-left font-mono font-bold text-[#111111] hover:text-[#FE2C55] cursor-pointer"
                >
                  {formatTimestamp(interpretation.resultMoment.start, true)} –{" "}
                  {formatTimestamp(interpretation.resultMoment.end, true)}
                  {interpretation.resultMoment.confidence !== undefined
                    ? ` (conf ${interpretation.resultMoment.confidence.toFixed(3)})`
                    : ""}
                </button>
              ) : (
                <span className="text-[#6B7280]">None returned</span>
              )}
            </div>

            {/* Core Action Region — DERIVED */}
            <div className="p-3 rounded-2xl bg-[#F8F9FA] border border-[#E5E7EB]/70 flex flex-col gap-1">
              <div className="flex items-center justify-between gap-2">
                <span className="font-bold text-[#111111]">Core Action Region</span>
                <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-[#E0F2FE] text-[#0369A1]">
                  DERIVED
                </span>
              </div>
              {interpretation.coreActionRegion ? (
                <button
                  type="button"
                  onClick={() => onSeekTo(interpretation.coreActionRegion!.start)}
                  className="text-left font-mono font-bold text-[#111111] hover:text-[#FE2C55] cursor-pointer"
                >
                  {formatTimestamp(interpretation.coreActionRegion.start, true)} –{" "}
                  {formatTimestamp(interpretation.coreActionRegion.end, true)}
                </button>
              ) : (
                <span className="text-[#6B7280]">No demo/result overlap</span>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Right: Candidate Moments (Top 3) */}
      <div className="lg:col-span-5 bg-white rounded-3xl p-5 sm:p-6 border border-[#E5E7EB] shadow-xs flex flex-col gap-3">
        <div className="flex items-center gap-2 mb-1">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FE2C55" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <polygon points="12 2 2 7 12 12 22 7 12 2" />
            <polyline points="2 17 12 22 22 17" />
            <polyline points="2 12 12 17 22 12" />
          </svg>
          <h3 className="text-sm sm:text-base font-bold text-[#111111]">
            Candidate Moments ({top3.length})
          </h3>
        </div>

        {top3.length === 0 ? (
          <p className="text-xs text-[#6B7280]">No candidate moments returned for this query.</p>
        ) : (
          <div className="flex flex-col gap-2">
            {top3.map((win, index) => {
              const isSelected = activeWindowIndex === index;
              const isTop = index === 0;

              return (
                <button
                  key={`${win.start}-${win.end}-${index}`}
                  type="button"
                  onClick={() => onSelectWindow(index, true)}
                  className={`w-full text-left p-3 rounded-2xl border transition-all duration-200 cursor-pointer flex items-center justify-between gap-3 focus:outline-none focus:ring-2 focus:ring-[#FE2C55] ${
                    isSelected
                      ? "bg-[#FFF0F5] border-[#FE2C55]/40 shadow-2xs"
                      : "bg-white hover:bg-[#F8F9FA] border-[#E5E7EB]"
                  }`}
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <span className="text-xs font-mono font-bold text-[#6B7280]">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <div className="flex flex-col min-w-0">
                      <span className="text-sm font-mono font-black text-[#111111]">
                        {formatTimestamp(win.start, true)} – {formatTimestamp(win.end, true)}
                      </span>
                      <span className="text-[11px] font-mono text-[#6B7280]">
                        Ranking confidence: {win.confidence.toFixed(4)}
                      </span>
                    </div>
                  </div>

                  <div>
                    {isTop ? (
                      <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-bold bg-[#FFEBEF] text-[#FE2C55] border border-[#FE2C55]/15">
                        Top match
                      </span>
                    ) : (
                      <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-[#F3F4F6] text-[#6B7280]">
                        Rank #{index + 1}
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
