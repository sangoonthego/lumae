"use client";

import React from "react";
import Image from "next/image";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { AppHeader } from "@/components/layout/AppHeader";
import { AppFooter } from "@/components/layout/AppFooter";
import { useAnalysis } from "@/context/AnalysisContext";

export default function LibraryPage() {
  const router = useRouter();
  const { loadSampleDemo } = useAnalysis();

  const handleLoadSample = async () => {
    await loadSampleDemo();
    router.push("/analyze");
  };

  return (
    <div className="relative min-h-screen flex flex-col bg-white text-[#111111] overflow-x-hidden">
      <AppHeader />

      <main className="relative z-10 flex-1 max-w-5xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-10 sm:py-14 flex flex-col gap-8">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-1.5 px-3 py-0.5 rounded-full text-xs font-bold bg-[#FFEBEF] text-[#FE2C55] mb-2">
              Bundled Sample Asset
            </div>
            <h1 className="text-3xl sm:text-4xl font-black text-[#111111]">
              Video <span className="text-[#FE2C55]">Library</span>
            </h1>
            <p className="text-xs sm:text-sm text-[#6B7280] mt-1">
              Launch the bundled local sample MP4 or upload your own MP4 (≤ 150s) for Live API v1 grounding.
            </p>
          </div>

          <Link
            href="/analyze"
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[#000000] text-white text-xs sm:text-sm font-bold hover:bg-[#222222] transition-all self-start sm:self-center"
          >
            <span>+ Upload New Video</span>
          </Link>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="bg-white rounded-3xl p-4 border border-[#E5E7EB] shadow-xs flex flex-col justify-between hover:shadow-md transition-all">
            <div>
              <div className="relative aspect-[16/10] w-full rounded-2xl overflow-hidden bg-black/5 mb-3">
                <Image
                  src="/mock/perfume_ad_spray.jpg"
                  alt="LUMAE Bundled Sample Advertisement"
                  fill
                  sizes="(max-width: 768px) 100vw, 480px"
                  className="object-cover"
                />
                <span className="absolute bottom-2 right-2 bg-black/75 backdrop-blur-xs text-white text-[10px] font-mono px-1.5 py-0.5 rounded-sm">
                  MP4
                </span>
              </div>
              <div className="text-sm font-bold text-[#111111] mb-0.5">LUMAE Sample Advertisement</div>
              <div className="text-xs font-mono text-[#6B7280] mb-3">perfume_ad.mp4 (local bundled fixture)</div>
            </div>
            <button
              type="button"
              onClick={() => void handleLoadSample()}
              className="w-full py-2.5 rounded-full bg-[#000000] hover:bg-[#222222] text-white text-xs font-bold transition-all text-center cursor-pointer"
            >
              Load Sample into Analyze →
            </button>
          </div>

          <div className="bg-[#F8F9FA] rounded-3xl p-6 border border-dashed border-[#D1D5DB] flex flex-col justify-center items-center text-center gap-3">
            <h2 className="text-base font-bold text-[#111111]">Analyze Your Own Advertisement</h2>
            <p className="text-xs sm:text-sm text-[#6B7280] max-w-sm">
              Upload any standard H.264 MP4 up to 150 seconds and 150 MiB to run Live API v1 inference or explicit Demo Data Mode testing.
            </p>
            <Link
              href="/analyze"
              className="px-5 py-2.5 rounded-full bg-white border border-[#E5E7EB] hover:border-[#111111] text-[#111111] text-xs font-bold transition-all"
            >
              Go to Upload Workspace →
            </Link>
          </div>
        </div>
      </main>

      <AppFooter />
    </div>
  );
}
