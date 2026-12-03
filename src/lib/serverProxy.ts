/** Server-only upstream proxy utilities for keeping LUMAE_API_TOKEN out of browser bundles. */

export function upstreamApiBase(): string | null {
  const raw = (process.env.LUMAE_API_BASE_URL || process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL || "").trim();
  if (!raw) return null;
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    return raw.replace(/\/$/, "");
  } catch {
    return null;
  }
}

export function upstreamAuthHeaders(): Record<string, string> {
  const token = (process.env.LUMAE_API_TOKEN || "").trim();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export function proxyErrorJson(code: string, message: string, retryable: boolean, status: number, detailCode?: string): Response {
  return Response.json(
    {
      schema_version: "1.0",
      error: { code, message, retryable, ...(detailCode ? { detail_code: detailCode } : {}) },
    },
    { status },
  );
}
