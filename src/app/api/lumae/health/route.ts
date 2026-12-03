import { proxyErrorJson, upstreamApiBase, upstreamAuthHeaders } from "@/lib/serverProxy";

export async function GET() {
  const base = upstreamApiBase();
  if (!base) {
    return proxyErrorJson("MODEL_UNAVAILABLE", "Server proxy backend URL is not configured (set LUMAE_API_BASE_URL).", true, 503);
  }
  try {
    const res = await fetch(`${base}/health`, {
      headers: upstreamAuthHeaders(),
      cache: "no-store",
      signal: AbortSignal.timeout(10_000),
    });
    const text = await res.text();
    return new Response(text, {
      status: res.status,
      headers: { "Content-Type": res.headers.get("content-type") || "application/json" },
    });
  } catch {
    return proxyErrorJson("MODEL_UNAVAILABLE", "Could not reach analysis backend health endpoint.", true, 503);
  }
}
