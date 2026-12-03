"use client";

import React from "react";
import Link from "next/link";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="min-h-screen flex flex-col items-center justify-center bg-white text-[#111111] px-4 text-center gap-4">
      <div className="inline-flex px-3 py-1 rounded-full bg-[#FEE2E2] text-[#DC2626] text-xs font-bold">
        Application Error
      </div>
      <h1 className="text-2xl sm:text-3xl font-black">Something went wrong</h1>
      <p className="text-sm text-[#6B7280] max-w-md">
        {error.message || "An unexpected client error occurred while rendering this view."}
      </p>
      <div className="flex items-center gap-3 pt-2">
        <button
          type="button"
          onClick={reset}
          className="px-5 py-2.5 rounded-full bg-[#000000] text-white text-sm font-bold hover:bg-[#222222] cursor-pointer"
        >
          Try again
        </button>
        <Link
          href="/analyze"
          className="px-5 py-2.5 rounded-full bg-white border border-[#E5E7EB] text-sm font-semibold text-[#111111] hover:bg-[#F8F9FA]"
        >
          Return to Analyze
        </Link>
      </div>
    </div>
  );
}
