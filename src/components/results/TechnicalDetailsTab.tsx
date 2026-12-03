"use client";

import React from "react";
import type { AnalysisResponse, ModelInfoResponse, QueryPrediction } from "@/lib/analysisTypes";
import { formatTimestamp } from "@/lib/analysisView";

interface TechnicalDetailsTabProps {
  analysis: AnalysisResponse;
  prediction: QueryPrediction;
  modelInfo: ModelInfoResponse | null;
  mode: "mock" | "real";
}

export function TechnicalDetailsTab({
  analysis,
  prediction,
  modelInfo,
  mode,
}: TechnicalDetailsTabProps) {
  const analysisSpecs = [
    { label: "Analysis ID", value: analysis.analysisId },
    { label: "Schema Version", value: analysis.schemaVersion },
    { label: "Model ID", value: analysis.model.id },
    { label: "Model Stage", value: analysis.model.stage },
    { label: "Execution Mode", value: mode === "mock" ? "Demo Data Mode (API v1 mock wire)" : "Live API v1" },
    { label: "Video Metadata", value: `${analysis.video.filename} · ${formatTimestamp(analysis.video.durationSeconds)} · ${analysis.video.width}×${analysis.video.height} (${analysis.video.codec})` },
    { label: "Temporal Resolution", value: `${prediction.saliencyClipDurationSeconds}s clip stride` },
    { label: "Active Query Intent", value: prediction.intent },
    { label: "Candidate Windows", value: `${prediction.windows.length} returned` },
  ];

  return (
    <div className="flex flex-col gap-6">
      {/* Current Analysis Scope */}
      <div className="w-full bg-white rounded-3xl p-5 sm:p-6 border border-[#E5E7EB] shadow-xs flex flex-col gap-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2 border-b border-[#E5E7EB]">
          <div>
            <h3 className="text-base font-bold text-[#111111]">Current Analysis Metadata</h3>
            <p className="text-xs text-[#6B7280]">
              Provenance and raw outputs for this specific video and query submission.
            </p>
          </div>
          <span className="text-xs font-mono font-semibold text-[#FE2C55] bg-[#FFEBEF] px-3 py-1 rounded-full border border-[#FE2C55]/20">
            API v1 · Current Analysis
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5 pt-1">
          {analysisSpecs.map((item) => (
            <div key={item.label} className="p-3.5 rounded-2xl bg-[#F8F9FA] border border-[#E5E7EB]/70 flex flex-col gap-1">
              <span className="text-[11px] font-bold text-[#6B7280] uppercase tracking-wide">{item.label}</span>
              <span className="text-xs sm:text-sm font-mono font-semibold text-[#111111] break-all">{item.value}</span>
            </div>
          ))}
        </div>

        {/* Raw Saliency Preservation (may contain negative numbers) */}
        <div className="p-4 rounded-2xl bg-[#F8F9FA] border border-[#E5E7EB]/70 flex flex-col gap-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-bold text-[#6B7280] uppercase tracking-wide">
              Raw Saliency Scores (Unnormalized · May Be Negative)
            </span>
            <span className="text-[11px] font-mono text-[#6B7280]">
              {prediction.rawSaliencyScores.length} clips @ {prediction.saliencyClipDurationSeconds}s
            </span>
          </div>
          {prediction.rawSaliencyScores.length > 0 ? (
            <code className="text-xs font-mono text-[#111111] break-all">
              [{prediction.rawSaliencyScores.map((s) => s.toFixed(4)).join(", ")}]
            </code>
          ) : (
            <span className="text-xs text-[#6B7280]">No saliency scores returned.</span>
          )}
        </div>
      </div>

      {/* Model-Level Benchmark Scope (strictly separated from per-video analysis) */}
      {modelInfo && (
        <div className="w-full bg-white rounded-3xl p-5 sm:p-6 border border-[#E5E7EB] shadow-xs flex flex-col gap-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2 border-b border-[#E5E7EB]">
            <div>
              <h3 className="text-base font-bold text-[#111111]">
                Model-Level Reference Benchmark ({modelInfo.benchmark.dataset})
              </h3>
              <p className="text-xs text-[#6B7280]">
                Held-out dataset metrics for {modelInfo.model.displayName ?? modelInfo.model.id}. These values never describe accuracy on the uploaded video.
              </p>
            </div>
            <span className="text-xs font-mono font-semibold text-[#111111] bg-[#F8F9FA] px-3 py-1 rounded-full border border-[#E5E7EB]">
              GET /api/v1/model
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 text-xs">
            {[
              ["MR R1@0.5", modelInfo.benchmark.MR_R1_0_5],
              ["MR R1@0.7", modelInfo.benchmark.MR_R1_0_7],
              ["MR mAP", modelInfo.benchmark.MR_mAP],
              ["MR mAP@0.5", modelInfo.benchmark.MR_mAP_0_5],
              ["MR mAP@0.75", modelInfo.benchmark.MR_mAP_0_75],
              ["MR short mAP", modelInfo.benchmark.MR_short_mAP],
              ["MR middle mAP", modelInfo.benchmark.MR_middle_mAP],
              ["MR long mAP", modelInfo.benchmark.MR_long_mAP],
              ["HL VeryGood mAP", modelInfo.benchmark.HL_VeryGood_mAP],
              ["HL VeryGood HIT1", modelInfo.benchmark.HL_VeryGood_HIT1],
            ].map(([label, val]) => (
              <div key={String(label)} className="p-3 rounded-2xl bg-[#F8F9FA] border border-[#E5E7EB]/70">
                <div className="text-[11px] text-[#6B7280] font-semibold">{label}</div>
                <div className="text-sm font-mono font-black text-[#111111] mt-0.5">{Number(val).toFixed(2)}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
