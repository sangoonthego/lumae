"use client";

import React, { useCallback, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { AppHeader } from "@/components/layout/AppHeader";
import { AppFooter } from "@/components/layout/AppFooter";
import { VideoPlayer } from "@/components/results/VideoPlayer";
import { MomentTimeline } from "@/components/results/MomentTimeline";
import { MomentExplorerTab } from "@/components/results/MomentExplorerTab";
import { AllCandidatesTab } from "@/components/results/AllCandidatesTab";
import { TechnicalDetailsTab } from "@/components/results/TechnicalDetailsTab";
import type { PlayIntervalCommand, SeekCommand } from "@/components/media/MediaPlayer";
import { useAnalysis } from "@/context/AnalysisContext";
import { formatTimestamp } from "@/lib/analysisView";

export default function ResultsPage() {
  const router = useRouter();
  const {
    mode,
    video,
    analysis,
    modelInfo,
    activePrediction,
    activeWindow,
    activeWindowIndex,
    selectQueryPrediction,
    selectWindowIndex,
  } = useAnalysis();

  // Playback state stays strictly local to ResultsPage so 4Hz timeupdate ticks never re-render the root provider.
  const [currentTime, setCurrentTime] = useState(0);
  const [playIntervalCommand, setPlayIntervalCommand] = useState<PlayIntervalCommand | null>(null);
  const [seekCommand, setSeekCommand] = useState<SeekCommand | null>(null);
  const [activeTab, setActiveTab] = useState<"explorer" | "all" | "technical">("explorer");
  const cmdNonceRef = useRef(0);

  const handleSeek = useCallback((seconds: number) => {
    cmdNonceRef.current += 1;
    setSeekCommand({ time: seconds, nonce: cmdNonceRef.current });
  }, []);

  const handlePlayWindow = useCallback((start: number, end: number) => {
    cmdNonceRef.current += 1;
    setPlayIntervalCommand({ start, end, nonce: cmdNonceRef.current });
  }, []);

  const handleSelectWindow = useCallback(
    (index: number, autoPlay = false) => {
      selectWindowIndex(index);
      const chosen = activePrediction?.windows[index];
      if (chosen) {
        if (autoPlay) handlePlayWindow(chosen.start, chosen.end);
        else handleSeek(chosen.start);
      }
    },
    [activePrediction, handlePlayWindow, handleSeek, selectWindowIndex],
  );

  if (!video || !analysis || !activePrediction) {
    return (
      <div className="relative min-h-screen flex flex-col bg-white text-[#111111]">
        <AppHeader />
        <main className="flex-1 max-w-2xl w-full mx-auto px-4 py-16 flex flex-col items-center text-center gap-5">
          <h1 className="text-2xl sm:text-3xl font-black">No analysis results yet</h1>
          <p className="text-sm text-[#6B7280]">
            Upload an MP4 video and submit a query to view temporal grounding results.
          </p>
          <Link
            href="/analyze"
            className="px-6 py-3 rounded-full bg-[#000000] text-white text-sm font-bold hover:bg-[#222222]"
          >
            Start Analysis →
          </Link>
        </main>
        <AppFooter />
      </div>
    );
  }

  const durationSeconds = analysis.video.durationSeconds || video.durationSeconds;
  const activeSpan = activeWindow ? Math.max(0, activeWindow.end - activeWindow.start) : 0;

  return (
    <div className="relative min-h-screen flex flex-col bg-white text-[#111111] overflow-x-hidden">
      <AppHeader />

      <main className="relative z-10 flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-10 flex flex-col gap-8 sm:gap-10">
        {mode === "mock" && (
          <div className="rounded-2xl bg-[#FEF3C7] border border-[#F59E0B]/40 px-4 py-2.5 text-xs font-semibold text-[#92400E] flex items-center justify-between gap-2">
            <span>Demo Data Mode — Illustrative API v1 predictions (not live model inference).</span>
            <span className="font-mono">{analysis.analysisId}</span>
          </div>
        )}

        {/* Query Switcher when multiple queries were submitted */}
        {analysis.predictions.length > 1 && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-bold text-[#6B7280] mr-1">Submitted queries:</span>
            {analysis.predictions.map((pred) => {
              const selected = pred.queryId === activePrediction.queryId;
              return (
                <button
                  key={pred.queryId}
                  type="button"
                  onClick={() => selectQueryPrediction(pred.queryId)}
                  className={`px-3.5 py-1.5 rounded-full text-xs font-bold transition-all cursor-pointer ${
                    selected
                      ? "bg-[#000000] text-white shadow-xs"
                      : "bg-[#F8F9FA] text-[#4B5563] border border-[#E5E7EB] hover:text-[#111111]"
                  }`}
                >
                  {pred.intent.replace("_", " ")} ({pred.windows.length})
                </button>
              );
            })}
          </div>
        )}

        {/* Top Section: Video Player & Match Summary */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <div className="lg:col-span-6 w-full">
            <VideoPlayer
              video={video}
              activeWindow={activeWindow}
              playIntervalCommand={playIntervalCommand}
              seekCommand={seekCommand}
              onTimeUpdate={setCurrentTime}
            />
          </div>

          <div className="lg:col-span-6 flex flex-col gap-5">
            <div className="flex items-start justify-between gap-4">
              <div className="flex flex-col gap-1.5">
                <div className="inline-flex items-center gap-1.5 px-3 py-0.5 rounded-full text-[11px] font-bold bg-[#FFEBEF] text-[#FE2C55] w-fit shadow-2xs">
                  <span>ANALYSIS RESULT · {analysis.model.id}</span>
                </div>
                <h1 className="text-2xl sm:text-3xl font-black tracking-tight text-[#111111]">
                  Your matching moment
                </h1>
              </div>

              <div className="inline-flex items-center gap-1.5 px-3.5 py-1 rounded-full text-xs font-bold bg-[#DCFCE7]/70 border border-[#86EFAC]/40 text-[#16A34A] shadow-2xs flex-shrink-0">
                <span>Completed</span>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="bg-white rounded-2xl p-4 sm:p-5 border border-[#E5E7EB] shadow-xs flex flex-col justify-between">
                <div>
                  <span className="text-[11px] font-extrabold text-[#FE2C55] tracking-wider uppercase">
                    {activeWindow
                      ? activeWindowIndex === 0
                        ? "TOP MATCH (MODEL_OUTPUT)"
                        : `CANDIDATE #${activeWindowIndex + 1} (MODEL_OUTPUT)`
                      : "NO MATCH RETURNED"}
                  </span>
                  <div className="text-2xl sm:text-3xl font-black font-mono text-[#FE2C55] mt-1 tracking-tight">
                    {activeWindow
                      ? `${formatTimestamp(activeWindow.start, true)} – ${formatTimestamp(activeWindow.end, true)}`
                      : "—"}
                  </div>
                </div>
                <div className="text-xs text-[#6B7280] font-medium mt-2">
                  {activeWindow
                    ? `Segment ${activeSpan.toFixed(1)}s · Ranking conf ${activeWindow.confidence.toFixed(4)}`
                    : "Model returned zero intervals for this query."}
                </div>
              </div>

              <div className="bg-white rounded-2xl p-4 sm:p-5 border border-[#E5E7EB] shadow-xs flex flex-col justify-between">
                <div className="flex items-center justify-between text-xs font-bold text-[#111111]">
                  <span>Query</span>
                  <span className="font-mono text-[10px] text-[#6B7280]">{activePrediction.intent}</span>
                </div>
                <p className="text-xs sm:text-sm text-[#4B5563] font-normal leading-relaxed mt-1 line-clamp-3">
                  {activePrediction.query}
                </p>
                <div className="text-[10px] text-[#9CA3AF] font-mono mt-2 truncate">
                  Video: {analysis.video.filename}
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                type="button"
                disabled={!activeWindow}
                onClick={() => activeWindow && handlePlayWindow(activeWindow.start, activeWindow.end)}
                className="inline-flex items-center justify-center gap-2 px-6 py-3 text-sm font-bold text-white bg-[#000000] hover:bg-[#222222] disabled:opacity-40 disabled:cursor-not-allowed rounded-full shadow-md hover:shadow-lg transition-all active:scale-[0.98] cursor-pointer"
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                  <path d="M5 3.868v16.264c0 .858.94 1.383 1.666.936l13.011-8.132a1.096 1.096 0 0 0 0-1.872L6.666 2.932C5.94 2.485 5 3.01 5 3.868Z" />
                </svg>
                <span>Play Moment</span>
              </button>

              <button
                type="button"
                onClick={() => router.push("/analyze")}
                className="inline-flex items-center justify-center gap-2 px-5 py-3 text-sm font-semibold text-[#111111] bg-white hover:bg-[#F8F9FA] border border-[#E5E7EB] hover:border-[#111111]/40 rounded-full shadow-2xs hover:shadow-xs transition-all active:scale-[0.98] cursor-pointer"
              >
                <span>Refine Query</span>
              </button>
            </div>
          </div>
        </div>

        <MomentTimeline
          durationSeconds={durationSeconds}
          prediction={activePrediction}
          activeWindowIndex={activeWindowIndex}
          currentTime={currentTime}
          onSelectWindow={handleSelectWindow}
          onSeek={handleSeek}
        />

        {/* Accessible Tabs */}
        <div className="flex flex-col gap-6">
          <div role="tablist" aria-label="Analysis result views" className="flex flex-wrap items-center gap-2">
            {(
              [
                ["explorer", "Moment Explorer"],
                ["all", `All Candidates (${activePrediction.windows.length})`],
                ["technical", "Technical Details"],
              ] as const
            ).map(([tabKey, label]) => (
              <button
                key={tabKey}
                role="tab"
                type="button"
                aria-selected={activeTab === tabKey}
                onClick={() => setActiveTab(tabKey)}
                className={`px-5 py-2 text-xs sm:text-sm font-bold rounded-full transition-all cursor-pointer ${
                  activeTab === tabKey
                    ? "bg-[#000000] text-white shadow-xs"
                    : "bg-white text-[#6B7280] hover:text-[#111111] border border-[#E5E7EB]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div role="tabpanel" className="animate-fade-in">
            {activeTab === "explorer" && (
              <MomentExplorerTab
                videoUrl={video.objectUrl}
                durationSeconds={durationSeconds}
                prediction={activePrediction}
                activeWindowIndex={activeWindowIndex}
                interpretation={analysis.interpretation}
                onSeekTo={handleSeek}
                onSelectWindow={handleSelectWindow}
              />
            )}

            {activeTab === "all" && (
              <AllCandidatesTab
                prediction={activePrediction}
                activeWindowIndex={activeWindowIndex}
                mode={mode}
                onSelectWindow={handleSelectWindow}
              />
            )}

            {activeTab === "technical" && (
              <TechnicalDetailsTab
                analysis={analysis}
                prediction={activePrediction}
                modelInfo={modelInfo}
                mode={mode}
              />
            )}
          </div>
        </div>
      </main>

      <AppFooter />
    </div>
  );
}
