"use client";

import React from "react";
import type { TemporalWindow } from "@/lib/analysisTypes";
import type { SelectedVideo } from "@/lib/analysisMachine";
import { MediaPlayer, type PlayIntervalCommand, type SeekCommand } from "@/components/media/MediaPlayer";

interface VideoPlayerProps {
  video: SelectedVideo;
  activeWindow: TemporalWindow | null;
  playIntervalCommand: PlayIntervalCommand | null;
  seekCommand: SeekCommand | null;
  onTimeUpdate: (time: number) => void;
}

export function VideoPlayer({
  video,
  activeWindow,
  playIntervalCommand,
  seekCommand,
  onTimeUpdate,
}: VideoPlayerProps) {
  return (
    <MediaPlayer
      src={video.objectUrl}
      durationHint={video.durationSeconds}
      highlightInterval={activeWindow ? { start: activeWindow.start, end: activeWindow.end } : null}
      playIntervalCommand={playIntervalCommand}
      seekCommand={seekCommand}
      onTimeUpdate={onTimeUpdate}
      ariaLabel={`Video player for ${video.filename}`}
    />
  );
}
