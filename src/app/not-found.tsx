import React from "react";
import Link from "next/link";

export default function NotFound() {
  return (
    <div className="min-h-screen flex flex-col items-center justify-center bg-white text-[#111111] px-4 text-center gap-4">
      <div className="inline-flex px-3 py-1 rounded-full bg-[#FFEBEF] text-[#FE2C55] text-xs font-bold">
        404
      </div>
      <h1 className="text-2xl sm:text-3xl font-black">Page not found</h1>
      <p className="text-sm text-[#6B7280] max-w-md">
        The requested LUMAE route does not exist.
      </p>
      <Link
        href="/analyze"
        className="px-6 py-2.5 rounded-full bg-[#000000] text-white text-sm font-bold hover:bg-[#222222]"
      >
        Go to Analyze →
      </Link>
    </div>
  );
}
