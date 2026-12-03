/** Server-only upstream proxy utilities for keeping LUMAE_API_TOKEN out of browser bundles. */

import { timingSafeEqual } from "node:crypto";

export const PROXY_MAX_UPLOAD_BYTES =
  Number(process.env.LUMAE_MAX_UPLOAD_BYTES) || 150 * 1024 * 1024;
export const PROXY_MULTIPART_OVERHEAD_BYTES = 512 * 1024;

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

export function proxyErrorJson(
  code: string,
  message: string,
  retryable: boolean,
  status: number,
  detailCode?: string,
): Response {
  return Response.json(
    {
      schema_version: "1.0",
      error: { code, message, retryable, ...(detailCode ? { detail_code: detailCode } : {}) },
    },
    { status },
  );
}

/**
 * Optional front-door authorization for publicly exposed Next.js deployments.
 * Attaching a server-side LUMAE_API_TOKEN alone does NOT authorize anonymous public callers.
 * When LUMAE_PROXY_CLIENT_TOKEN is set, callers must present X-LUMAE-Client-Token.
 */
export function verifyProxyClientAuth(request: Request): Response | null {
  const required = (process.env.LUMAE_PROXY_CLIENT_TOKEN || "").trim();
  if (!required) return null;
  const presented = (request.headers.get("x-lumae-client-token") || "").trim();
  const a = Buffer.from(required, "utf8");
  const b = Buffer.from(presented, "utf8");
  if (a.length !== b.length || !timingSafeEqual(a, b)) {
    return proxyErrorJson(
      "MODEL_UNAVAILABLE",
      "Proxy client authorization is required.",
      false,
      401,
      "PROXY_AUTH_REQUIRED",
    );
  }
  return null;
}

export function checkProxyContentLength(request: Request): Response | null {
  const raw = request.headers.get("content-length");
  if (!raw) return null;
  const parsed = Number(raw);
  const limit = PROXY_MAX_UPLOAD_BYTES + PROXY_MULTIPART_OVERHEAD_BYTES;
  if (Number.isFinite(parsed) && parsed > limit) {
    return proxyErrorJson(
      "UNSUPPORTED_VIDEO",
      `Upload exceeds the ${Math.round(PROXY_MAX_UPLOAD_BYTES / (1024 * 1024))} MiB proxy size limit.`,
      false,
      413,
      "VIDEO_TOO_LARGE",
    );
  }
  return null;
}
