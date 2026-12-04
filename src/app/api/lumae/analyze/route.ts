import {
  checkProxyContentLength,
  proxyErrorJson,
  upstreamApiBase,
  upstreamAuthHeaders,
  verifyProxyClientAuth,
} from "@/lib/serverProxy";

const PROXY_TIMEOUT_MS = Number(process.env.LUMAE_PROXY_TIMEOUT_MS) || 195_000;

export async function POST(request: Request) {
  const authDenied = verifyProxyClientAuth(request);
  if (authDenied) return authDenied;

  const sizeDenied = checkProxyContentLength(request);
  if (sizeDenied) return sizeDenied;

  const base = upstreamApiBase();
  if (!base) {
    return proxyErrorJson("MODEL_UNAVAILABLE", "Server proxy backend URL is not configured (set LUMAE_API_BASE_URL).", true, 503);
  }
  const contentType = request.headers.get("content-type");
  const headers: Record<string, string> = { ...upstreamAuthHeaders() };
  if (contentType) headers["Content-Type"] = contentType;
  const contentLength = request.headers.get("content-length");
  if (contentLength) headers["Content-Length"] = contentLength;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), PROXY_TIMEOUT_MS);
  const onAbort = () => controller.abort();
  request.signal.addEventListener("abort", onAbort, { once: true });

  try {
    const res = await fetch(`${base}/api/v1/analyze`, {
      method: "POST",
      headers,
      body: request.body,
      // @ts-expect-error Node.js fetch requires duplex: "half" for streaming request bodies.
      duplex: "half",
      signal: controller.signal,
    });
    const text = await res.text();
    return new Response(text, {
      status: res.status,
      headers: { "Content-Type": res.headers.get("content-type") || "application/json" },
    });
  } catch {
    if (request.signal.aborted) {
      return proxyErrorJson("UNKNOWN_ERROR", "Analysis request cancelled by client.", true, 499);
    }
    return proxyErrorJson("ANALYSIS_TIMEOUT", "Upstream analysis backend did not respond in time.", true, 504);
  } finally {
    clearTimeout(timer);
    request.signal.removeEventListener("abort", onAbort);
  }
}
