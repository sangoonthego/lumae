"use client";

import React from "react";
import Image from "next/image";
import { useRouter } from "next/navigation";
import { AppHeader } from "@/components/layout/AppHeader";
import { AppFooter } from "@/components/layout/AppFooter";
import { useAnalysis } from "@/context/AnalysisContext";
import { presets, type QueryIntent } from "@/lib/analysisTypes";

const QUERY_EXAMPLES: Array<{
  id: string;
  presetId: string;
  title: string;
  intent: QueryIntent;
  badge: string;
  query: string;
  image: string;
}> = [
  {
    id: "demo",
    presetId: "demo",
    title: "Product Usage Demonstration",
    intent: "demo_moment",
    badge: "MODEL_OUTPUT",
    query: presets[1].query,
    image: "/mock/perfume_ad_spray.jpg",
  },
  {
    id: "hook",
    presetId: "hook",
    title: "Opening Hook Introduction",
    intent: "hook_candidate",
    badge: "HEURISTIC",
    query: presets[0].query,
    image: "/mock/perfume_bottle.jpg",
  },
  {
    id: "result",
    presetId: "result",
    title: "Post-Usage Benefit / Result",
    intent: "benefit_moment",
    badge: "MODEL_OUTPUT",
    query: presets[2].query,
    image: "/mock/perfume_ad_thumb.jpg",
  },
];

export default function ExamplesPage() {
  const router = useRouter();
  const { loadSampleDemo, setMode } = useAnalysis();

  const handleLoadExample = async (item: (typeof QUERY_EXAMPLES)[number]) => {
    setMode("mock");
    await loadSampleDemo({ text: item.query, intent: item.intent, presetId: item.presetId });
    router.push("/analyze");
  };

  return (
    <div className="relative min-h-screen flex flex-col bg-white text-[#111111] overflow-x-hidden">
      <AppHeader />

      <main className="relative z-10 flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-10 sm:py-14 flex flex-col gap-8">
        <div className="flex flex-col items-start gap-2">
          <div className="inline-flex items-center gap-1.5 px-3 py-0.5 rounded-full text-xs font-bold bg-[#FFEBEF] text-[#FE2C55]">
            Interactive Query Presets
          </div>
          <h1 className="text-3xl sm:text-4xl font-black text-[#111111]">
            Curated Advertisement <span className="text-[#FE2C55]">Prompts</span>
          </h1>
          <p className="text-sm sm:text-base text-[#6B7280] max-w-2xl">
            Each preset loads the bundled sample MP4 (<code className="font-mono">perfume_ad.mp4</code>) in explicit Demo Data Mode with a distinct API v1 query intent so you can run the full grounding flow end-to-end.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {QUERY_EXAMPLES.map((item) => (
            <div
              key={item.id}
              className="bg-white rounded-3xl p-4 border border-[#E5E7EB] shadow-xs flex flex-col justify-between hover:shadow-md transition-all group"
            >
              <div>
                <div className="relative aspect-[16/10] w-full rounded-2xl overflow-hidden bg-black/5 mb-4">
                  <Image
                    src={item.image}
                    alt={item.title}
                    fill
                    sizes="(max-width: 768px) 100vw, 340px"
                    className="object-cover group-hover:scale-105 transition-transform duration-300"
                  />
                  <span className="absolute top-2.5 left-2.5 bg-black/75 backdrop-blur-xs text-white text-[10px] font-mono font-semibold px-2 py-0.5 rounded-full">
                    {item.badge}
                  </span>
                </div>

                <h3 className="font-bold text-base text-[#111111] mb-2">{item.title}</h3>

                <div className="text-xs text-[#6B7280] bg-[#F8F9FA] p-3 rounded-xl border border-[#E5E7EB]/60 mb-4">
                  <span className="font-semibold text-[#111111] block mb-1">Query ({item.intent}):</span>
                  &ldquo;{item.query}&rdquo;
                </div>
              </div>

              <button
                type="button"
                onClick={() => void handleLoadExample(item)}
                className="w-full py-2.5 px-3 rounded-full bg-[#000000] hover:bg-[#222222] text-white text-xs font-bold transition-all text-center cursor-pointer"
              >
                Load Preset in Analyze →
              </button>
            </div>
          ))}
        </div>
      </main>

      <AppFooter />
    </div>
  );
}
