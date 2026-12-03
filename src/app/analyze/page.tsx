"use client";

import React, { useState } from "react";
import { useRouter } from "next/navigation";
import { AppHeader } from "@/components/layout/AppHeader";
import { AppFooter } from "@/components/layout/AppFooter";
import { VideoDropzone } from "@/components/upload/VideoDropzone";
import { UploadedVideoCard } from "@/components/upload/UploadedVideoCard";
import { QueryInput } from "@/components/upload/QueryInput";
import { useAnalysis } from "@/context/AnalysisContext";
import type { MockScenario } from "@/lib/analysisTypes";

const SCENARIOS: Array<{ value: MockScenario; label: string }> = [
  { value: "standard", label: "Standard (nullable Hook)" },
  { value: "confident_hook", label: "Confident Hook detected" },
  { value: "no_predictions", label: "Empty predictions" },
  { value: "video_too_long", label: "VIDEO_TOO_LONG error" },
  { value: "malformed_response", label: "MALFORMED_RESPONSE error" },
];

export default function AnalyzePage() {
  const router = useRouter();
  const {
    mode,
    setMode,
    scenario,
    setScenario,
    status,
    video,
    queryText,
    queryIntent,
    selectedPresetId,
    includePresets,
    modelInfo,
    modelError,
    error,
    maxDurationSeconds,
    maxUploadBytes,
    setQueryText,
    selectPresetQuery,
    setQueryIntent,
    setIncludePresets,
    uploadCustomVideo,
    loadSampleDemo,
    removeVideo,
    startAnalysis,
    refreshModelInfo,
  } = useAnalysis();

  const [localError, setLocalError] = useState<string | null>(null);

  const isBusy = status === "validating" || status === "uploading" || status === "processing";
  const hasVideo = Boolean(video);
  const hasQuery = Boolean(queryText.trim());
  const isReadyToSubmit = hasVideo && hasQuery && !isBusy;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!hasVideo) {
      setLocalError("Please upload an MP4 video or load the bundled sample before analyzing.");
      return;
    }
    if (!hasQuery) {
      setLocalError("Please describe the moment you want to find.");
      return;
    }
    setLocalError(null);
    void startAnalysis();
    router.push("/analyze/processing");
  };

  const displayError = localError ?? error?.message ?? null;

  return (
    <div className="relative min-h-screen flex flex-col bg-white text-[#111111] overflow-x-hidden">
      <AppHeader />

      <main className="relative z-10 flex-1 max-w-4xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 sm:py-12">
        <div className="flex flex-col items-start mb-6 sm:mb-8">
          <div className="inline-flex items-center gap-1.5 px-3.5 py-1 rounded-full text-xs font-bold bg-[#FFEBEF] text-[#FE2C55] mb-4 shadow-2xs">
            <svg width="10" height="10" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M5 3.868v16.264c0 .858.94 1.383 1.666.936l13.011-8.132a1.096 1.096 0 0 0 0-1.872L6.666 2.932C5.94 2.485 5 3.01 5 3.868Z" />
            </svg>
            <span>Video Moment Intelligence</span>
          </div>

          <h1 className="text-3xl sm:text-5xl font-black tracking-tight text-[#111111] leading-tight mb-2">
            Analyze a <span className="text-[#FE2C55]">video</span>
          </h1>

          <p className="text-sm sm:text-base text-[#6B7280]">
            Upload an advertisement MP4 (≤ {maxDurationSeconds}s) and describe the moment to locate via{" "}
            {modelInfo?.model.displayName ?? "Moment-DETR API v1"}.
          </p>
        </div>

        {/* Explicit Runtime Mode / Backend Status Banner (no silent mock fallback) */}
        <div className="mb-6 rounded-2xl border border-[#E5E7EB] bg-[#F8F9FA] p-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs sm:text-sm font-semibold">
              <span
                className={`px-2.5 py-0.5 rounded-full text-xs font-bold ${
                  mode === "mock" ? "bg-[#FEF3C7] text-[#92400E]" : "bg-[#ECFDF5] text-[#065F46]"
                }`}
              >
                {mode === "mock" ? "Demo Data Mode" : "Live API v1"}
              </span>
              <span className="text-[#6B7280]">
                {mode === "mock"
                  ? "Illustrative wire responses decoded through the real API v1 schema."
                  : modelInfo
                    ? `Connected: ${modelInfo.model.id} (${modelInfo.model.stage})`
                    : "Awaiting backend metadata from GET /api/v1/model"}
              </span>
            </div>

            {mode === "mock" ? (
              <div className="flex items-center gap-2 text-xs">
                <label htmlFor="mock-scenario" className="text-[#6B7280] font-medium">
                  Scenario:
                </label>
                <select
                  id="mock-scenario"
                  value={scenario}
                  onChange={(e) => setScenario(e.target.value as MockScenario)}
                  className="rounded-lg border border-[#E5E7EB] bg-white px-2.5 py-1 text-xs font-semibold text-[#111111]"
                >
                  {SCENARIOS.map((s) => (
                    <option key={s.value} value={s.value}>
                      {s.label}
                    </option>
                  ))}
                </select>
              </div>
            ) : (
              <button
                type="button"
                onClick={refreshModelInfo}
                className="text-xs font-semibold text-[#111111] hover:text-[#FE2C55] underline underline-offset-4 cursor-pointer"
              >
                Check backend
              </button>
            )}
          </div>

          {mode === "real" && modelError && (
            <div role="alert" className="rounded-xl bg-[#FEF2F2] border border-[#FCA5A5] p-3 text-xs text-[#991B1B] flex flex-wrap items-center justify-between gap-2">
              <span>
                <strong>{modelError.code}:</strong> {modelError.message}
              </span>
              <button
                type="button"
                onClick={() => setMode("mock")}
                className="px-3 py-1 rounded-full bg-white border border-[#FCA5A5] text-[#991B1B] font-bold hover:bg-[#FEE2E2] cursor-pointer"
              >
                Switch explicitly to Demo Data Mode
              </button>
            </div>
          )}
        </div>

        <form onSubmit={handleSubmit} className="flex flex-col gap-6 sm:gap-8">
          <div className="flex flex-col gap-4">
            <VideoDropzone
              onVideoSelected={(file) => {
                setLocalError(null);
                void uploadCustomVideo(file);
              }}
              onUseSampleDemo={() => {
                setLocalError(null);
                void loadSampleDemo();
              }}
              maxDurationSeconds={maxDurationSeconds}
              maxUploadBytes={maxUploadBytes}
              disabled={isBusy}
            />

            {status === "validating" && (
              <div className="text-xs font-medium text-[#6B7280] px-1">
                Validating MP4 duration and dimensions...
              </div>
            )}

            {video && (
              <div className="animate-fade-in">
                <UploadedVideoCard video={video} onRemove={removeVideo} disabled={isBusy} />
              </div>
            )}
          </div>

          <div className="pt-2">
            <QueryInput
              query={queryText}
              intent={queryIntent}
              selectedChipId={selectedPresetId}
              includePresets={includePresets}
              onChange={(val) => {
                setLocalError(null);
                setQueryText(val);
              }}
              onSelectChip={(id, text, intent) => {
                setLocalError(null);
                selectPresetQuery(id, text, intent);
              }}
              onChangeIntent={setQueryIntent}
              onToggleIncludePresets={setIncludePresets}
              disabled={isBusy}
            />
          </div>

          {displayError && (
            <div
              role="alert"
              className="p-3.5 rounded-xl bg-[#FEE2E2] border border-[#FCA5A5] text-[#DC2626] text-xs sm:text-sm font-semibold flex items-center gap-2"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <circle cx="12" cy="12" r="10" />
                <line x1="12" x2="12" y1="8" y2="12" />
                <line x1="12" x2="12.01" y1="16" y2="16" />
              </svg>
              <span>{displayError}</span>
            </div>
          )}

          <div className="flex justify-center pt-4 sm:pt-6">
            <button
              type="submit"
              disabled={!isReadyToSubmit}
              className="inline-flex items-center justify-center gap-2 px-10 py-4 text-base font-bold text-white bg-[#000000] hover:bg-[#222222] disabled:opacity-40 disabled:cursor-not-allowed rounded-full shadow-md hover:shadow-lg transition-all active:scale-[0.98] cursor-pointer min-w-[240px]"
            >
              <span>{isBusy ? "Running Analysis..." : "Find Moments"}</span>
              <span className="text-white/80">→</span>
            </button>
          </div>
        </form>
      </main>

      <AppFooter />
    </div>
  );
}
