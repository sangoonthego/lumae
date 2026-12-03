"use client";

import React from "react";
import { MediaPlayer } from "@/components/media/MediaPlayer";

export function HeroVideoPreview() {
  return (
    <div className="relative w-full max-w-lg lg:max-w-xl mx-auto">
      <div className="relative z-10 bg-white rounded-3xl p-3 sm:p-4 shadow-[0_20px_50px_rgba(0,0,0,0.12)] border border-[#E5E7EB] transform md:rotate-1 hover:rotate-0 transition-transform duration-500 overflow-hidden">
        <MediaPlayer
          src="/mock/perfume_ad.mp4"
          poster="/mock/perfume_bottle.jpg"
          durationHint={25}
          highlightInterval={{ start: 5.4, end: 7.7 }}
          ariaLabel="Illustrative advertisement demo video"
          aspectClassName="aspect-[4/3] sm:aspect-[16/10]"
        />

        <div className="mt-3 flex items-center justify-between gap-3 px-2 py-1">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-[#FFEBEF] flex items-center justify-center text-[#FE2C55] flex-shrink-0">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <path d="M12 2l2.4 7.2L22 12l-7.6 2.8L12 22l-2.4-7.2L2 12l7.6-2.8z" />
              </svg>
            </div>
            <div>
              <div className="text-[10px] font-semibold text-[#6B7280] tracking-wide uppercase">
                Illustrative demo moment
              </div>
              <div className="text-sm sm:text-base font-black font-mono text-[#FE2C55] tracking-tight">
                00:05.4 – 00:07.7
              </div>
            </div>
          </div>
          <span className="text-[11px] font-semibold text-[#6B7280] bg-[#F8F9FA] px-2.5 py-1 rounded-full border border-[#E5E7EB]">
            Sample preview
          </span>
        </div>
      </div>
    </div>
  );
}
