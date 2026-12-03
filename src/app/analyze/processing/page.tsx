"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { AppHeader } from "@/components/layout/AppHeader";
import { AppFooter } from "@/components/layout/AppFooter";
import { ProcessingVideoPreview } from "@/components/processing/ProcessingVideoPreview";
import { QueryContextCard } from "@/components/processing/QueryContextCard";
import { ProcessingStagesList, type PipelineStageItem } from "@/components/processing/ProcessingStagesList";
import { useAnalysis } from "@/context/AnalysisContext";
import { formatTimestamp } from "@/lib/analysisView";

const STAGE_DEFS = [
  { id: 1, title: "Validating video", description: "Checking MP4 format, size bounds, and duration limits." },
  { id: 2, title: "Uploading & probing", description: "Streaming MP4 payload and verifying video stream metadata." },
  { id: 3, title: "Extracting visual & text features", description: "Sampling clip frames and encoding query with CLIP ViT-B/32." },
  { id: 4, title: "Running temporal grounding", description: "Executing Moment-DETR cross-attention and span prediction." },
  { id: 5, title: "Decoding & validating schema 1.0", description: "Validating ranked windows, raw saliency, and Lumae interpretation." },
];

export default function ProcessingPage() {
  const router = useRouter();
  const { mode, status, video, queryText, error, startAnalysis, cancelAnalysis } = useAnalysis();

  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [processingTicks, setProcessingTicks] = useState(0);

  const isActive = status === "uploading" || status === "processing";
  const isCompleted = status === "success";
  const isFailed = status === "error" || status === "cancelled";

  // Elapsed timer stops cleanly once terminal.
  useEffect(() => {
    if (!isActive) return;
    const timer = window.setInterval(() => {
      setElapsedSeconds((prev) => Number((prev + 0.1).toFixed(1)));
    }, 100);
    return () => window.clearInterval(timer);
  }, [isActive]);

  // Increment indeterminate progress ticks strictly inside the interval callback while processing.
  useEffect(() => {
    if (status !== "processing") return;
    const timer = window.setInterval(() => {
      setProcessingTicks((prev) => Math.min(14, prev + 1));
    }, 450);
    return () => window.clearInterval(timer);
  }, [status]);

  const visualStageIndex = isCompleted
    ? STAGE_DEFS.length - 1
    : status === "uploading"
      ? 1
      : status === "processing"
        ? processingTicks >= 4
          ? 3
          : 2
        : processingTicks > 0
          ? 3
          : 1;

  const stageProgress = isCompleted
    ? 100
    : status === "uploading"
      ? 35
      : status === "processing"
        ? Math.min(92, 20 + processingTicks * 5)
        : 0;

  // Navigate to results strictly on genuine success.
  useEffect(() => {
    if (status !== "success") return;
    const redirectTimer = window.setTimeout(() => {
      router.push("/analyze/results");
    }, 450);
    return () => window.clearTimeout(redirectTimer);
  }, [status, router]);

  const stages = useMemo<PipelineStageItem[]>(() => {
    return STAGE_DEFS.map((def, idx) => {
      let itemStatus: PipelineStageItem["status"] = "pending";
      if (isCompleted) {
        itemStatus = "completed";
      } else if (isFailed) {
        itemStatus = idx < visualStageIndex ? "completed" : idx === visualStageIndex ? "failed" : "pending";
      } else if (isActive) {
        itemStatus = idx < visualStageIndex ? "completed" : idx === visualStageIndex ? "running" : "pending";
      }
      const detail =
        idx === 0 && video
          ? `MP4 · ${formatTimestamp(video.durationSeconds)} · ${video.width}×${video.height}`
          : idx === visualStageIndex && isFailed && error
            ? error.message
            : idx === visualStageIndex && isActive
              ? mode === "mock"
                ? "Demo Data Mode · API v1 schema decoder"
                : "Live API v1 · awaiting backend response"
              : undefined;
      return { ...def, status: itemStatus, detail };
    });
  }, [error, isActive, isCompleted, isFailed, mode, video, visualStageIndex]);

  // Guard direct navigation without a selected video or active run.
  if (!video && status === "idle") {
    return (
      <div className="relative min-h-screen flex flex-col bg-white text-[#111111]">
        <AppHeader />
        <main className="flex-1 max-w-2xl w-full mx-auto px-4 py-16 flex flex-col items-center text-center gap-5">
          <h1 className="text-2xl sm:text-3xl font-black">No active analysis</h1>
          <p className="text-sm text-[#6B7280]">
            Select an MP4 video and describe a query on the Analyze screen to start temporal grounding.
          </p>
          <Link
            href="/analyze"
            className="px-6 py-3 rounded-full bg-[#000000] text-white text-sm font-bold hover:bg-[#222222]"
          >
            Go to Analyze →
          </Link>
        </main>
        <AppFooter />
      </div>
    );
  }

  const currentStepNumber = Math.min(STAGE_DEFS.length, visualStageIndex + 1);

  return (
    <div className="relative min-h-screen flex flex-col bg-white text-[#111111] overflow-x-hidden">
      <AppHeader />

      <main className="relative z-10 flex-1 max-w-[1320px] w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 sm:py-10">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-14 items-start">
          {/* Left Column */}
          <div className="lg:col-span-5 flex flex-col gap-5 w-full">
            {video && <ProcessingVideoPreview video={video} />}
            <QueryContextCard query={queryText} />
          </div>

          {/* Right Column */}
          <div className="lg:col-span-7 flex flex-col gap-6 w-full">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h1 className="text-2xl sm:text-4xl font-black tracking-tight text-[#111111] leading-tight">
                  {isFailed ? (
                    <>
                      Analysis <span className="text-[#DC2626]">{status === "cancelled" ? "cancelled" : "failed"}</span>
                    </>
                  ) : isCompleted ? (
                    <>
                      Moment <span className="text-[#16A34A]">ready</span>
                    </>
                  ) : (
                    <>
                      Finding your <span className="text-[#FE2C55]">moment...</span>
                    </>
                  )}
                </h1>
                <p className="text-xs sm:text-sm text-[#6B7280] mt-1">
                  {mode === "mock"
                    ? "Running explicit Demo Data Mode through the API v1 decoder."
                    : "Executing real HTTP request against the LUMAE API v1 backend."}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#F8F9FA] border border-[#E5E7EB] text-xs font-mono font-bold text-[#111111]">
                  <span>
                    Step {currentStepNumber} of {STAGE_DEFS.length}
                  </span>
                </div>

                <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#F8F9FA] border border-[#E5E7EB] text-xs font-mono font-bold text-[#111111]">
                  <span>{elapsedSeconds.toFixed(1)}s</span>
                </div>

                <div
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1 rounded-full text-xs font-bold border ${
                    isFailed
                      ? "bg-[#FEE2E2] text-[#DC2626] border-[#FCA5A5]"
                      : isCompleted
                        ? "bg-[#DCFCE7] text-[#16A34A] border-[#86EFAC]"
                        : "bg-[#FFEBEF] text-[#FE2C55] border-[#FE2C55]/20"
                  }`}
                >
                  <span>
                    {status === "cancelled"
                      ? "Cancelled"
                      : status === "error"
                        ? "Error"
                        : isCompleted
                          ? "Completed"
                          : "Analyzing"}
                  </span>
                </div>
              </div>
            </div>

            <ProcessingStagesList stages={stages} stageProgress={stageProgress} />

            {isFailed && error && (
              <div role="alert" className="rounded-2xl bg-[#FEF2F2] border border-[#FCA5A5] p-4 flex flex-col gap-3">
                <div className="text-sm font-bold text-[#991B1B]">
                  {error.cancelled ? "Request cancelled" : `${error.code}${error.detailCode ? ` (${error.detailCode})` : ""}`}
                </div>
                <p className="text-xs sm:text-sm text-[#7F1D1D]">{error.message}</p>
                <div className="flex flex-wrap items-center gap-3 pt-1">
                  {error.retryable && (
                    <button
                      type="button"
                      onClick={() => {
                        setElapsedSeconds(0);
                        setProcessingTicks(0);
                        void startAnalysis();
                      }}
                      className="px-5 py-2 rounded-full bg-[#000000] text-white text-xs font-bold hover:bg-[#222222] cursor-pointer"
                    >
                      Retry Analysis
                    </button>
                  )}
                  <Link
                    href="/analyze"
                    className="px-5 py-2 rounded-full bg-white border border-[#E5E7EB] text-[#111111] text-xs font-semibold hover:bg-[#F8F9FA]"
                  >
                    Back to Analyze
                  </Link>
                </div>
              </div>
            )}

            <div className="flex items-center justify-between text-xs text-[#6B7280] pt-1 px-1">
              <span className="flex items-center gap-1.5">
                <span className={`w-1.5 h-1.5 rounded-full ${mode === "mock" ? "bg-[#D97706]" : "bg-[#16A34A]"}`} />
                {mode === "mock" ? "Demo Data Mode · API v1 Schema 1.0" : "Live API v1 · Moment-DETR"}
              </span>

              {isActive && (
                <button
                  type="button"
                  onClick={cancelAnalysis}
                  className="text-[#DC2626] hover:underline font-semibold cursor-pointer"
                >
                  Cancel request
                </button>
              )}
            </div>
          </div>
        </div>
      </main>

      <AppFooter />
    </div>
  );
}
