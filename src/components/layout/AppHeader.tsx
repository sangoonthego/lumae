"use client";

import React from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { BrandLogo } from "@/components/ui/BrandLogo";
import { useAnalysis } from "@/context/AnalysisContext";

export function AppHeader() {
  const pathname = usePathname();
  const router = useRouter();
  const { mode, setMode, resetAnalysis } = useAnalysis();

  const isAnalyzeActive = pathname.startsWith("/analyze");
  const isExamplesActive = pathname === "/examples";
  const isLibraryActive = pathname === "/library";
  const isResearchActive = pathname === "/research";

  const handleNewAnalysis = () => {
    resetAnalysis();
    router.push("/analyze");
  };

  const navItems = [
    { href: "/analyze", label: "Analyze", active: isAnalyzeActive },
    { href: "/examples", label: "Examples", active: isExamplesActive },
    { href: "/library", label: "Library", active: isLibraryActive },
    { href: "/research", label: "Research", active: isResearchActive },
  ];

  return (
    <header className="relative z-20 w-full border-b border-[#E5E7EB]/80 bg-white/90 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-18 flex items-center justify-between gap-3">
        <div className="flex-shrink-0">
          <BrandLogo size="md" />
        </div>

        <nav
          className="hidden md:flex items-center gap-1 bg-[#F8F9FA] p-1.5 rounded-full border border-[#E5E7EB]/70 shadow-xs"
          aria-label="Main Navigation"
        >
          {navItems.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              aria-current={item.active ? "page" : undefined}
              className={`px-5 py-1.5 text-sm font-semibold rounded-full transition-all duration-200 ${
                item.active
                  ? "bg-[#000000] text-white shadow-xs"
                  : "text-[#6B7280] hover:text-[#111111] hover:bg-white/80"
              }`}
            >
              {item.label}
            </Link>
          ))}
        </nav>

        <div className="flex items-center gap-2 sm:gap-3">
          <button
            type="button"
            onClick={() => setMode(mode === "mock" ? "real" : "mock")}
            title="Switch between Live API v1 mode and explicit Demo Data Mode"
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[11px] font-bold border transition-all cursor-pointer ${
              mode === "mock"
                ? "bg-[#FEF3C7] text-[#92400E] border-[#F59E0B]/40 hover:bg-[#FDE68A]"
                : "bg-[#ECFDF5] text-[#065F46] border-[#10B981]/30 hover:bg-[#D1FAE5]"
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${mode === "mock" ? "bg-[#D97706]" : "bg-[#10B981]"}`}
              aria-hidden="true"
            />
            <span>{mode === "mock" ? "Demo Data Mode" : "Live API Mode"}</span>
          </button>

          {pathname.includes("/results") ? (
            <button
              type="button"
              onClick={handleNewAnalysis}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs sm:text-sm font-semibold text-[#111111] bg-white border border-[#E5E7EB] hover:border-[#111111] rounded-full shadow-2xs hover:shadow-xs transition-all active:scale-[0.98] cursor-pointer"
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M12 5v14M5 12h14" />
              </svg>
              <span>New analysis</span>
            </button>
          ) : (
            <Link
              href="/analyze"
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs sm:text-sm font-semibold text-white bg-[#000000] hover:bg-[#222222] rounded-full shadow-2xs hover:shadow-xs transition-all active:scale-[0.98]"
            >
              <span>Analyze</span>
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M5 12h14M12 5l7 7-7 7" />
              </svg>
            </Link>
          )}
        </div>
      </div>

      <nav
        className="flex md:hidden items-center justify-around px-4 py-2 bg-[#F8F9FA] border-t border-[#E5E7EB]/60"
        aria-label="Mobile Navigation"
      >
        {navItems.map((item) => (
          <Link
            key={item.href}
            href={item.href}
            aria-current={item.active ? "page" : undefined}
            className={`px-3 py-1 text-xs font-semibold rounded-full ${
              item.active ? "bg-[#000000] text-white" : "text-[#6B7280]"
            }`}
          >
            {item.label}
          </Link>
        ))}
      </nav>
    </header>
  );
}
