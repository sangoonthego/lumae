import type { AnalysisResponse, QueryPrediction, TemporalWindow } from "./analysisTypes";

export function normalizeSaliency(raw: readonly number[]): number[] {
  if (!raw.length) return [];
  const min = Math.min(...raw), max = Math.max(...raw), range = max - min;
  return raw.map(value => range === 0 ? 0 : (value - min) / range);
}

export function saliencyPoints(prediction: QueryPrediction) {
  const normalized = normalizeSaliency(prediction.rawSaliencyScores);
  return prediction.rawSaliencyScores.map((raw, index) => ({
    time: index * prediction.saliencyClipDurationSeconds,
    raw,
    normalized: normalized[index],
  }));
}

export function selectPrediction(analysis: AnalysisResponse | null, queryId: string): QueryPrediction | null {
  return analysis?.predictions.find(prediction => prediction.queryId === queryId) ?? null;
}

export function visibleTimelineWindows(analysis: AnalysisResponse): Array<{ prediction: QueryPrediction; window: TemporalWindow }> {
  return analysis.predictions.flatMap(prediction => {
    if (prediction.intent === "hook_candidate" && analysis.interpretation.hook.candidate === null) return [];
    return prediction.windows.slice(0, 1).map(window => ({ prediction, window }));
  });
}

export function formatTimestamp(seconds: number, withTenths = false): string {
  const safe = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
  const mins = Math.floor(safe / 60);
  const secs = safe - mins * 60;
  if (withTenths) {
    const fixed = secs.toFixed(1).padStart(4, "0");
    return `${String(mins).padStart(2, "0")}:${fixed}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(Math.floor(secs)).padStart(2, "0")}`;
}

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function clampPercentage(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, value));
}

export function buildDurationTicks(durationSeconds: number, count = 6): number[] {
  const safe = Number.isFinite(durationSeconds) && durationSeconds > 0 ? durationSeconds : 1;
  const steps = Math.max(2, count);
  const ticks: number[] = [];
  for (let i = 0; i < steps; i++) {
    const value = (safe * i) / (steps - 1);
    ticks.push(Number(value.toFixed(safe < 10 ? 1 : 0)));
  }
  return ticks;
}
