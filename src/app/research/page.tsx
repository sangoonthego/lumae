import React from "react";
import Link from "next/link";
import { AppHeader } from "@/components/layout/AppHeader";
import { AppFooter } from "@/components/layout/AppFooter";
import { mockModelInfoWire } from "@/lib/mockAnalysis";

export default function ResearchPage() {
  const benchmark = mockModelInfoWire.benchmark;
  const highlights = [
    {
      title: "Moment-DETR Architecture",
      desc: "Direct temporal interval prediction using bipartite Hungarian matching, eliminating complex sliding-window heuristics and anchor post-processing.",
      badge: "Architecture",
    },
    {
      title: "CLIP Multimodal Embeddings",
      desc: "Frozen CLIP ViT-B/32 visual and text features sampled at 2-second clip resolution (up to 150s / 75 clips per video).",
      badge: "Encoding",
    },
    {
      title: "Explicit Provenance Boundaries",
      desc: "Separates held-out dataset benchmarks (GET /api/v1/model), per-video MODEL_OUTPUT intervals, DERIVED overlaps, and nullable HEURISTIC hooks.",
      badge: "Semantics v1",
    },
    {
      title: "Reproducible LUMAE D1500 Research",
      desc: "Offline dataset preparation, frozen Train-1200 / Val-150 / Test-378 splits, and multi-seed evaluation remain strictly isolated from serving runtime.",
      badge: "Reproducibility",
    },
  ];

  return (
    <div className="relative min-h-screen flex flex-col bg-white text-[#111111] overflow-x-hidden">
      <AppHeader />

      <main className="relative z-10 flex-1 max-w-5xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-10 sm:py-14 flex flex-col gap-10">
        <div className="flex flex-col items-start gap-2">
          <div className="inline-flex items-center gap-1.5 px-3 py-0.5 rounded-full text-xs font-bold bg-[#FFEBEF] text-[#FE2C55]">
            Research & Methodology
          </div>
          <h1 className="text-3xl sm:text-5xl font-black text-[#111111] tracking-tight">
            Moment-DETR & <span className="text-[#FE2C55]">CLIP</span> Grounding
          </h1>
          <p className="text-sm sm:text-base text-[#6B7280] max-w-2xl leading-relaxed">
            LUMAE grounds natural-language queries to temporal intervals in advertisement videos through a frozen API schema 1.0 boundary.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {highlights.map((item) => (
            <div
              key={item.title}
              className="bg-white rounded-3xl p-6 border border-[#E5E7EB] shadow-xs flex flex-col justify-between hover:shadow-sm transition-all"
            >
              <div>
                <span className="text-xs font-mono font-bold text-[#FE2C55] bg-[#FFEBEF] px-2.5 py-1 rounded-full mb-3 inline-block">
                  {item.badge}
                </span>
                <h2 className="text-lg font-bold text-[#111111] mb-2">{item.title}</h2>
                <p className="text-xs sm:text-sm text-[#6B7280] leading-relaxed">{item.desc}</p>
              </div>
            </div>
          ))}
        </div>

        <div className="bg-white rounded-3xl p-6 border border-[#E5E7EB] shadow-xs flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-[#111111]">
                Baseline Reference Benchmark ({benchmark.dataset})
              </h2>
              <p className="text-xs text-[#6B7280]">
                Model-level held-out evaluation for {mockModelInfoWire.model.display_name}. Never describes per-video accuracy.
              </p>
            </div>
            <span className="text-xs font-mono text-[#6B7280] bg-[#F8F9FA] px-3 py-1 rounded-full border border-[#E5E7EB]">
              {mockModelInfoWire.model.id}
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
            {[
              ["MR R1@0.5", benchmark.MR_R1_0_5],
              ["MR R1@0.7", benchmark.MR_R1_0_7],
              ["MR mAP", benchmark.MR_mAP],
              ["HL VeryGood mAP", benchmark.HL_VeryGood_mAP],
              ["HL HIT@1", benchmark.HL_VeryGood_HIT1],
            ].map(([label, val]) => (
              <div key={String(label)} className="p-3 rounded-2xl bg-[#F8F9FA] border border-[#E5E7EB]/70">
                <div className="text-[11px] text-[#6B7280] font-semibold">{label}</div>
                <div className="text-sm font-mono font-black text-[#111111] mt-0.5">{Number(val).toFixed(2)}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-[#F8F9FA] rounded-3xl p-6 sm:p-8 border border-[#E5E7EB] flex flex-col md:flex-row items-center justify-between gap-6">
          <div className="flex flex-col gap-1.5">
            <h2 className="text-lg font-black text-[#111111]">Open the Analysis Workspace</h2>
            <p className="text-xs sm:text-sm text-[#6B7280]">
              Connect to a Live API v1 backend or inspect illustrative responses in explicit Demo Data Mode.
            </p>
          </div>
          <Link
            href="/analyze"
            className="px-6 py-3 rounded-full bg-[#000000] hover:bg-[#222222] text-white text-sm font-bold shadow-sm transition-all flex-shrink-0"
          >
            Go to Analyze →
          </Link>
        </div>
      </main>

      <AppFooter />
    </div>
  );
}
