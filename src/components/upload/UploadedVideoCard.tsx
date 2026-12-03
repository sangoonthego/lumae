"use client";

import React from "react";
import type { SelectedVideo } from "@/lib/analysisMachine";
import { formatFileSize, formatTimestamp } from "@/lib/analysisView";

interface UploadedVideoCardProps {
  video: SelectedVideo;
  onRemove: () => void;
  disabled?: boolean;
}

export function UploadedVideoCard({ video, onRemove, disabled = false }: UploadedVideoCardProps) {
  return (
    <div className="w-full bg-white rounded-2xl p-3 sm:p-4 border border-[#E5E7EB] shadow-xs flex items-center justify-between gap-4 transition-all">
      <div className="flex items-center gap-4 min-w-0">
        {/* Real video frame preview — never a fabricated thumbnail */}
        <div className="relative w-28 sm:w-36 h-16 sm:h-20 rounded-xl overflow-hidden bg-black flex-shrink-0 border border-[#E5E7EB]/80">
          <video
            src={video.objectUrl}
            muted
            playsInline
            preload="metadata"
            aria-label={`Preview thumbnail of ${video.filename}`}
            className="w-full h-full object-cover"
          />
          <div className="absolute bottom-1.5 right-1.5 bg-black/75 backdrop-blur-xs text-white text-[10px] sm:text-xs font-mono font-semibold px-1.5 py-0.5 rounded-sm">
            {formatTimestamp(video.durationSeconds)}
          </div>
        </div>

        <div className="min-w-0 flex flex-col justify-center">
          <div className="flex items-center gap-2 mb-1">
            <span className="font-bold text-sm sm:text-base text-[#111111] truncate">{video.filename}</span>
            {video.isSample && (
              <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-[#FFEBEF] text-[#FE2C55] flex-shrink-0">
                Sample MP4
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[#6B7280] font-mono">
            <span>{formatTimestamp(video.durationSeconds)}</span>
            <span>
              {video.width} × {video.height}
            </span>
            <span>{formatFileSize(video.fileSizeBytes)}</span>
          </div>
        </div>
      </div>

      <div className="flex items-center gap-3 pl-2 sm:pl-4 border-l border-[#E5E7EB]">
        <button
          type="button"
          disabled={disabled}
          onClick={onRemove}
          className="w-9 h-9 sm:w-10 sm:h-10 rounded-xl bg-white hover:bg-[#FFEBEF] text-[#6B7280] hover:text-[#FE2C55] border border-[#E5E7EB] hover:border-[#FE2C55]/30 flex items-center justify-center transition-all cursor-pointer disabled:opacity-50"
          aria-label="Remove selected video"
          title="Remove video"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M3 6h18" />
            <path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6" />
            <path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2" />
            <line x1="10" x2="10" y1="11" y2="17" />
            <line x1="14" x2="14" y1="11" y2="17" />
          </svg>
        </button>
      </div>
    </div>
  );
}
