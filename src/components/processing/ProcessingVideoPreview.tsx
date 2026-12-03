"use client";

import React from "react";
import type { SelectedVideo } from "@/lib/analysisMachine";
import { formatTimestamp } from "@/lib/analysisView";
import { MediaPlayer } from "@/components/media/MediaPlayer";

interface ProcessingVideoPreviewProps {
  video: SelectedVideo;
}

export function ProcessingVideoPreview({ video }: ProcessingVideoPreviewProps) {
  return (
    <div className="w-full flex flex-col gap-2.5">
      <MediaPlayer
        src={video.objectUrl}
        durationHint={video.durationSeconds}
        ariaLabel={`Preview of ${video.filename}`}
        aspectClassName="aspect-[4/3] sm:aspect-[16/10]"
      />

      <div className="text-xs font-mono text-[#6B7280] text-center px-1">
        Target video: <span className="font-semibold text-[#111111]">{video.filename}</span> ·{" "}
        {formatTimestamp(video.durationSeconds)} ({video.width} × {video.height})
      </div>
    </div>
  );
}
