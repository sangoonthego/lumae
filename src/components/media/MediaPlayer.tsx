"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { clampPercentage, formatTimestamp } from "@/lib/analysisView";

export interface HighlightInterval {
  start: number;
  end: number;
}

export interface PlayIntervalCommand {
  start: number;
  end: number;
  nonce: number;
}

export interface SeekCommand {
  time: number;
  nonce: number;
}

interface MediaPlayerProps {
  src: string;
  poster?: string;
  durationHint?: number;
  highlightInterval?: HighlightInterval | null;
  playIntervalCommand?: PlayIntervalCommand | null;
  seekCommand?: SeekCommand | null;
  onTimeUpdate?: (seconds: number) => void;
  ariaLabel?: string;
  aspectClassName?: string;
}

export function MediaPlayer({
  src,
  poster,
  durationHint = 0,
  highlightInterval = null,
  playIntervalCommand = null,
  seekCommand = null,
  onTimeUpdate,
  ariaLabel = "Advertisement video player",
  aspectClassName = "aspect-[16/10]",
}: MediaPlayerProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const intervalEndRef = useRef<number | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [loadedDuration, setLoadedDuration] = useState<number>(0);
  const [isMuted, setIsMuted] = useState(false);
  const [volume, setVolume] = useState(1);

  const effectiveDuration = loadedDuration > 0 ? loadedDuration : durationHint > 0 ? durationHint : 1;

  // Reset external video element whenever src changes (DOM events sync React state without cascading renders).
  useEffect(() => {
    intervalEndRef.current = null;
    const el = videoRef.current;
    if (el) {
      el.pause();
      el.currentTime = 0;
    }
  }, [src]);

  // Handle explicit seek command from timeline or explorer cards.
  useEffect(() => {
    if (!seekCommand || !videoRef.current) return;
    intervalEndRef.current = null;
    const target = Math.max(0, Math.min(effectiveDuration, seekCommand.time));
    videoRef.current.currentTime = target;
  }, [seekCommand, effectiveDuration]);

  // Handle "Play Moment" interval-bounded playback command.
  useEffect(() => {
    if (!playIntervalCommand || !videoRef.current) return;
    const start = Math.max(0, Math.min(effectiveDuration, playIntervalCommand.start));
    const end = Math.max(start, Math.min(effectiveDuration, playIntervalCommand.end));
    intervalEndRef.current = end;
    videoRef.current.currentTime = start;
    void videoRef.current.play().catch(() => {});
  }, [playIntervalCommand, effectiveDuration]);

  const handleTogglePlay = useCallback(() => {
    const el = videoRef.current;
    if (!el) return;
    if (!el.paused) {
      el.pause();
      intervalEndRef.current = null;
      setIsPlaying(false);
    } else {
      intervalEndRef.current = null;
      void el
        .play()
        .then(() => setIsPlaying(true))
        .catch(() => setIsPlaying(false));
    }
  }, []);

  const handleSeekTo = useCallback(
    (targetSeconds: number) => {
      const el = videoRef.current;
      const clamped = Math.max(0, Math.min(effectiveDuration, targetSeconds));
      intervalEndRef.current = null;
      if (el) el.currentTime = clamped;
      setCurrentTime(clamped);
      onTimeUpdate?.(clamped);
    },
    [effectiveDuration, onTimeUpdate],
  );

  const handleTimeUpdate = useCallback(() => {
    const el = videoRef.current;
    if (!el) return;
    const cur = el.currentTime;
    setCurrentTime(cur);
    onTimeUpdate?.(cur);
    if (intervalEndRef.current !== null && cur >= intervalEndRef.current) {
      el.pause();
      intervalEndRef.current = null;
      setIsPlaying(false);
    }
  }, [onTimeUpdate]);

  const handleToggleMute = useCallback(() => {
    const el = videoRef.current;
    if (!el) return;
    const nextMuted = !isMuted;
    el.muted = nextMuted;
    setIsMuted(nextMuted);
  }, [isMuted]);

  const handleVolumeChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const next = Number(e.target.value);
    const el = videoRef.current;
    setVolume(next);
    if (el) {
      el.volume = next;
      el.muted = next === 0;
    }
    setIsMuted(next === 0);
  }, []);

  const handleToggleFullscreen = useCallback(() => {
    const target = containerRef.current ?? videoRef.current;
    if (!target) return;
    if (document.fullscreenElement) {
      void document.exitFullscreen().catch(() => {});
    } else if (typeof target.requestFullscreen === "function") {
      void target.requestFullscreen().catch(() => {});
    }
  }, []);

  const handleScrubKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      const step = Math.max(1, effectiveDuration * 0.05);
      if (e.key === "ArrowRight") {
        e.preventDefault();
        handleSeekTo(currentTime + step);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        handleSeekTo(currentTime - step);
      } else if (e.key === "Home") {
        e.preventDefault();
        handleSeekTo(0);
      } else if (e.key === "End") {
        e.preventDefault();
        handleSeekTo(effectiveDuration);
      }
    },
    [currentTime, effectiveDuration, handleSeekTo],
  );

  const intervalStartPct = highlightInterval ? clampPercentage((highlightInterval.start / effectiveDuration) * 100) : 0;
  const intervalEndPct = highlightInterval ? clampPercentage((highlightInterval.end / effectiveDuration) * 100) : 0;
  const intervalWidthPct = Math.max(0, intervalEndPct - intervalStartPct);
  const playheadPct = clampPercentage((currentTime / effectiveDuration) * 100);

  return (
    <div
      ref={containerRef}
      className={`relative w-full rounded-3xl overflow-hidden bg-[#0D1117] shadow-[0_15px_35px_rgba(0,0,0,0.12)] border border-[#E5E7EB] group ${aspectClassName} flex items-center justify-center`}
    >
      <video
        ref={videoRef}
        src={src}
        poster={poster}
        aria-label={ariaLabel}
        onLoadedMetadata={() => {
          const d = videoRef.current?.duration;
          if (d && Number.isFinite(d) && d > 0) setLoadedDuration(d);
        }}
        onEmptied={() => {
          setLoadedDuration(0);
          setCurrentTime(0);
          setIsPlaying(false);
        }}
        onTimeUpdate={handleTimeUpdate}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => {
          intervalEndRef.current = null;
          setIsPlaying(false);
        }}
        playsInline
        preload="metadata"
        className="w-full h-full object-contain bg-black cursor-pointer"
        onClick={handleTogglePlay}
      />

      {!isPlaying && (
        <button
          type="button"
          onClick={handleTogglePlay}
          className="absolute inset-0 m-auto w-16 h-16 rounded-full bg-black/45 hover:bg-black/65 backdrop-blur-xs border border-white/40 flex items-center justify-center text-white transition-all transform hover:scale-105 active:scale-95 cursor-pointer shadow-lg z-10"
          aria-label="Play video"
        >
          <svg width="24" height="24" viewBox="0 0 24 24" fill="currentColor" className="ml-0.5" aria-hidden="true">
            <path d="M5 3.868v16.264c0 .858.94 1.383 1.666.936l13.011-8.132a1.096 1.096 0 0 0 0-1.872L6.666 2.932C5.94 2.485 5 3.01 5 3.868Z" />
          </svg>
        </button>
      )}

      <div className="absolute bottom-0 inset-x-0 bg-gradient-to-t from-black/90 via-black/55 to-transparent p-3.5 sm:p-4 pt-8 text-white flex flex-col gap-2 z-10">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={handleTogglePlay}
            className="text-white hover:text-[#25F4EE] transition-colors cursor-pointer"
            aria-label={isPlaying ? "Pause video" : "Play video"}
          >
            {isPlaying ? (
              <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <rect x="6" y="4" width="4" height="16" />
                <rect x="14" y="4" width="4" height="16" />
              </svg>
            ) : (
              <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <polygon points="5 3 19 12 5 21 5 3" />
              </svg>
            )}
          </button>

          <span className="text-xs font-mono text-white/90 whitespace-nowrap">
            {formatTimestamp(currentTime)} / {formatTimestamp(effectiveDuration)}
          </span>

          <div
            role="slider"
            tabIndex={0}
            aria-label="Seek video position"
            aria-valuemin={0}
            aria-valuemax={Math.round(effectiveDuration)}
            aria-valuenow={Math.round(currentTime)}
            onKeyDown={handleScrubKeyDown}
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              if (rect.width <= 0) return;
              const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
              handleSeekTo(pct * effectiveDuration);
            }}
            className="flex-1 h-2 bg-white/30 rounded-full cursor-pointer relative overflow-visible flex items-center focus:outline-none focus:ring-2 focus:ring-[#25F4EE]"
          >
            {highlightInterval && intervalWidthPct > 0 && (
              <div
                className="absolute top-0 bottom-0 bg-[#FE2C55] rounded-full shadow-[0_0_8px_#FE2C55]"
                style={{ left: `${intervalStartPct}%`, width: `${intervalWidthPct}%` }}
              >
                <span className="absolute -left-1 top-1/2 -translate-y-1/2 w-3 h-3 bg-white border-2 border-[#FE2C55] rounded-full shadow-xs" />
                <span className="absolute -right-1 top-1/2 -translate-y-1/2 w-3 h-3 bg-white border-2 border-[#FE2C55] rounded-full shadow-xs" />
              </div>
            )}

            <div
              className="absolute top-1/2 -translate-y-1/2 w-2.5 h-3.5 bg-white rounded-xs shadow-md pointer-events-none"
              style={{ left: `calc(${playheadPct}% - 4px)` }}
            />
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={handleToggleMute}
              className="text-white/80 hover:text-white transition-colors cursor-pointer"
              aria-label={isMuted ? "Unmute" : "Mute"}
            >
              {isMuted || volume === 0 ? (
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                  <line x1="23" y1="9" x2="17" y2="15" />
                  <line x1="17" y1="9" x2="23" y2="15" />
                </svg>
              ) : (
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                  <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                </svg>
              )}
            </button>

            <input
              type="range"
              min={0}
              max={1}
              step={0.1}
              value={isMuted ? 0 : volume}
              onChange={handleVolumeChange}
              aria-label="Volume level"
              className="hidden sm:block w-14 accent-[#FE2C55] cursor-pointer h-1"
            />
          </div>

          <button
            type="button"
            onClick={handleToggleFullscreen}
            className="text-white/80 hover:text-white transition-colors cursor-pointer"
            aria-label="Toggle fullscreen"
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <polyline points="15 3 21 3 21 9" />
              <polyline points="9 21 3 21 3 15" />
              <line x1="21" x2="14" y1="3" y2="10" />
              <line x1="3" x2="10" y1="21" y2="14" />
            </svg>
          </button>
        </div>
      </div>
    </div>
  );
}
