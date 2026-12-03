"use client";

import React, { useRef, useState, type DragEvent, type ChangeEvent, type KeyboardEvent } from "react";
import { DEFAULT_MAX_VIDEO_DURATION_SECONDS, MAX_UPLOAD_BYTES } from "@/lib/analysisTypes";

interface VideoDropzoneProps {
  onVideoSelected: (file: File) => void;
  onUseSampleDemo: () => void;
  maxDurationSeconds?: number;
  maxUploadBytes?: number;
  disabled?: boolean;
}

export function VideoDropzone({
  onVideoSelected,
  onUseSampleDemo,
  maxDurationSeconds = DEFAULT_MAX_VIDEO_DURATION_SECONDS,
  maxUploadBytes = MAX_UPLOAD_BYTES,
  disabled = false,
}: VideoDropzoneProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const maxMiB = Math.round(maxUploadBytes / (1024 * 1024));

  const validateAndSelect = (file: File) => {
    setErrorMessage(null);
    if (!file.type.includes("mp4") && !file.name.toLowerCase().endsWith(".mp4")) {
      setErrorMessage("Please upload an MP4 video file.");
      return;
    }
    if (file.size === 0) {
      setErrorMessage("Selected MP4 file is empty.");
      return;
    }
    if (file.size > maxUploadBytes) {
      setErrorMessage(`Video exceeds the ${maxMiB} MiB upload size limit.`);
      return;
    }
    onVideoSelected(file);
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled) setIsDragging(true);
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (disabled) return;
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      validateAndSelect(e.dataTransfer.files[0]);
    }
  };

  const handleFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      validateAndSelect(e.target.files[0]);
    }
    // Always reset so selecting the same file again after removal fires onChange.
    e.target.value = "";
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (disabled) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInputRef.current?.click();
    }
  };

  return (
    <div className="w-full">
      <input
        ref={fileInputRef}
        type="file"
        accept="video/mp4,.mp4"
        className="hidden"
        onChange={handleFileInputChange}
        disabled={disabled}
      />

      <div
        role="button"
        tabIndex={disabled ? -1 : 0}
        aria-disabled={disabled}
        aria-label={`Upload MP4 video up to ${maxDurationSeconds} seconds and ${maxMiB} MiB`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onKeyDown={handleKeyDown}
        onClick={() => !disabled && fileInputRef.current?.click()}
        className={`w-full rounded-2xl border-2 border-dashed transition-all duration-200 cursor-pointer p-8 sm:p-10 flex flex-col items-center justify-center text-center select-none focus:outline-none focus:ring-2 focus:ring-[#FE2C55] ${
          disabled ? "opacity-50 cursor-not-allowed" : ""
        } ${
          isDragging
            ? "border-[#FE2C55] bg-[#FFEBEF]/40 scale-[0.99]"
            : "border-[#E5E7EB] hover:border-[#FE2C55]/50 bg-white hover:bg-[#F8F9FA]"
        }`}
      >
        <div className="w-16 h-16 rounded-2xl bg-[#FFEBEF] flex items-center justify-center text-[#FE2C55] mb-4 shadow-2xs">
          <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242" />
            <path d="M12 12v9" />
            <path d="m16 16-4-4-4 4" />
          </svg>
        </div>

        <h3 className="text-base sm:text-lg font-bold text-[#111111] mb-1">
          Drop a video or click to upload
        </h3>

        <p className="text-xs sm:text-sm text-[#6B7280]">
          MP4 only · Up to {maxDurationSeconds} seconds · Max {maxMiB} MiB.
        </p>

        {errorMessage && (
          <div role="alert" className="mt-3 text-xs font-semibold text-[#DC2626] bg-[#FEE2E2] px-3 py-1.5 rounded-lg">
            {errorMessage}
          </div>
        )}
      </div>

      <div className="flex items-center justify-center gap-2 mt-3 text-xs text-[#6B7280]">
        <span>No video on hand?</span>
        <button
          type="button"
          disabled={disabled}
          onClick={onUseSampleDemo}
          className="text-[#FE2C55] font-semibold hover:underline cursor-pointer disabled:opacity-50"
        >
          Load bundled sample MP4
        </button>
      </div>
    </div>
  );
}
