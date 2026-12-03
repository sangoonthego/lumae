"use client";

import React, { useState } from "react";
import type { QueryPrediction, TemporalWindow } from "@/lib/analysisTypes";
import { buildDurationTicks, clampPercentage, formatTimestamp, saliencyPoints } from "@/lib/analysisView";

interface MomentTimelineProps {
  durationSeconds: number;
  prediction: QueryPrediction;
  activeWindowIndex: number;
  currentTime: number;
  onSelectWindow: (index: number, autoPlay?: boolean) => void;
  onSeek: (time: number) => void;
}

export function MomentTimeline({
  durationSeconds,
  prediction,
  activeWindowIndex,
  currentTime,
  onSelectWindow,
  onSeek,
}: MomentTimelineProps) {
  const [hovered, setHovered] = useState<{ window: TemporalWindow; index: number } | null>(null);

  const duration = Number.isFinite(durationSeconds) && durationSeconds > 0 ? durationSeconds : 1;
  const windows = prediction.windows;
  const ticks = buildDurationTicks(duration, 6);
  const points = saliencyPoints(prediction);

  const handleTrackClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(pct * duration);
  };

  const handleTrackKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = Math.max(1, duration * 0.05);
    if (e.key === "ArrowRight") {
      e.preventDefault();
      onSeek(Math.min(duration, currentTime + step));
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      onSeek(Math.max(0, currentTime - step));
    }
  };

  const playheadPct = clampPercentage((currentTime / duration) * 100);

  return (
    <div className="w-full bg-white rounded-3xl p-5 sm:p-6 border border-[#E5E7EB] shadow-xs flex flex-col gap-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h2 className="text-base sm:text-lg font-bold text-[#111111]">Moment Timeline</h2>
          <span className="text-xs font-mono font-medium text-[#6B7280]">
            00:00 – {formatTimestamp(duration)}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs font-medium text-[#6B7280]">
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-xs bg-[#FE2C55]" />
            <span>Rank #1 match</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-xs bg-[#CBD5E1]" />
            <span>Other candidates</span>
          </div>
          {points.length > 0 && (
            <div className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-xs bg-[#25F4EE]" />
              <span>Normalized saliency (display-only)</span>
            </div>
          )}
        </div>
      </div>

      {/* Display-only Normalized Saliency Bars (raw values remain preserved in Technical Details) */}
      {points.length > 0 && (
        <div className="flex items-end gap-1 h-12 px-0.5 pt-1" aria-label="Display-only normalized saliency profile">
          {points.map((pt, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => onSeek(Math.min(duration, pt.time))}
              title={`t=${formatTimestamp(pt.time)} · raw=${pt.raw.toFixed(3)} · norm=${pt.normalized.toFixed(2)}`}
              className="flex-1 h-full flex items-end group cursor-pointer focus:outline-none"
            >
              <span
                className="w-full rounded-t-sm bg-[#25F4EE]/60 group-hover:bg-[#FE2C55] transition-colors"
                style={{ height: `${Math.max(8, Math.round(pt.normalized * 100))}%` }}
              />
            </button>
          ))}
        </div>
      )}

      <div className="relative pt-2 pb-6">
        <div
          role="slider"
          tabIndex={0}
          aria-label="Moment timeline scrubber"
          aria-valuemin={0}
          aria-valuemax={Math.round(duration)}
          aria-valuenow={Math.round(currentTime)}
          onClick={handleTrackClick}
          onKeyDown={handleTrackKeyDown}
          className="relative w-full h-4 bg-[#E5E7EB] rounded-full cursor-pointer overflow-visible select-none focus:outline-none focus:ring-2 focus:ring-[#FE2C55]"
        >
          {windows.slice(1, 5).map((win, relIdx) => {
            const index = relIdx + 1;
            const isSelected = activeWindowIndex === index;
            const leftPct = clampPercentage((win.start / duration) * 100);
            const endPct = clampPercentage((win.end / duration) * 100);
            const widthPct = Math.max(1.5, endPct - leftPct);

            return (
              <button
                key={`${win.start}-${win.end}-${index}`}
                type="button"
                aria-label={`Select candidate #${index + 1} (${formatTimestamp(win.start, true)} to ${formatTimestamp(win.end, true)})`}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectWindow(index, true);
                }}
                onMouseEnter={() => setHovered({ window: win, index })}
                onMouseLeave={() => setHovered(null)}
                className={`absolute top-0 bottom-0 rounded-full cursor-pointer transition-all ${
                  isSelected
                    ? "bg-[#64748B] ring-2 ring-[#000000] z-20"
                    : "bg-[#CBD5E1] hover:bg-[#94A3B8] z-10"
                }`}
                style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
              />
            );
          })}

          {windows[0] && (() => {
            const top = windows[0];
            const leftPct = clampPercentage((top.start / duration) * 100);
            const endPct = clampPercentage((top.end / duration) * 100);
            const widthPct = Math.max(2, endPct - leftPct);
            return (
              <button
                type="button"
                aria-label={`Select top match (${formatTimestamp(top.start, true)} to ${formatTimestamp(top.end, true)})`}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectWindow(0, true);
                }}
                onMouseEnter={() => setHovered({ window: top, index: 0 })}
                onMouseLeave={() => setHovered(null)}
                className={`absolute top-0 bottom-0 bg-[#FE2C55] rounded-full cursor-pointer z-30 transition-all ${
                  activeWindowIndex === 0 ? "shadow-[0_0_12px_#FE2C55]" : "opacity-90 hover:opacity-100"
                }`}
                style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
              >
                <span className="absolute -left-1.5 top-1/2 -translate-y-1/2 w-4 h-4 bg-white border-2 border-[#FE2C55] rounded-full shadow-xs" />
                <span className="absolute -right-1.5 top-1/2 -translate-y-1/2 w-4 h-4 bg-white border-2 border-[#FE2C55] rounded-full shadow-xs" />
              </button>
            );
          })()}

          <div
            className="absolute -top-1.5 -bottom-1.5 w-1 bg-[#111111] rounded-full z-40 pointer-events-none shadow-sm"
            style={{ left: `calc(${playheadPct}% - 2px)` }}
          >
            <div className="absolute -top-1 -left-1 w-3 h-3 bg-[#111111] rounded-full" />
          </div>
        </div>

        {hovered && (
          <div
            className="absolute -top-8 px-2.5 py-1 rounded-md bg-[#111111] text-white text-[11px] font-mono font-semibold pointer-events-none transform -translate-x-1/2 z-50 whitespace-nowrap shadow-md"
            style={{
              left: `${clampPercentage(((hovered.window.start + hovered.window.end) / (2 * duration)) * 100)}%`,
            }}
          >
            {hovered.index === 0 ? "Top match: " : `Candidate #${hovered.index + 1}: `}
            {formatTimestamp(hovered.window.start, true)} – {formatTimestamp(hovered.window.end, true)} (conf{" "}
            {hovered.window.confidence.toFixed(3)})
          </div>
        )}

        <div className="relative w-full flex justify-between mt-3 text-xs font-mono text-[#9CA3AF] select-none">
          {ticks.map((tick, idx) => (
            <span key={idx} className="text-center">
              {formatTimestamp(tick)}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
