/** Pure, testable state reducer and helpers for the LUMAE analysis workflow. */

import type { AnalysisResponse, MockScenario, QueryDefinition, QueryIntent } from "./analysisTypes";
import { presets } from "./analysisTypes";
import type { LumaeApiException } from "./lumaeApi";

export type AnalysisLifecycleStatus =
  | "idle"
  | "validating"
  | "ready"
  | "uploading"
  | "processing"
  | "success"
  | "error"
  | "cancelled";

export interface SelectedVideo {
  file: File;
  objectUrl: string;
  filename: string;
  durationSeconds: number;
  width: number;
  height: number;
  codec: string;
  fileSizeBytes: number;
  isSample: boolean;
}

export interface AnalysisErrorState {
  code: string;
  message: string;
  retryable: boolean;
  cancelled?: boolean;
  detailCode?: string;
}

export interface AnalysisWorkflowState {
  mode: "mock" | "real";
  scenario: MockScenario;
  status: AnalysisLifecycleStatus;
  video: SelectedVideo | null;
  queryText: string;
  queryIntent: QueryIntent;
  selectedPresetId: string | null;
  includePresets: boolean;
  activeRunId: number;
  analysis: AnalysisResponse | null;
  activeQueryId: string | null;
  activeWindowIndex: number;
  error: AnalysisErrorState | null;
}

export function createInitialWorkflowState(mode: "mock" | "real"): AnalysisWorkflowState {
  return {
    mode,
    scenario: "standard",
    status: "idle",
    video: null,
    queryText: "",
    queryIntent: "demo_moment",
    selectedPresetId: null,
    includePresets: true,
    activeRunId: 0,
    analysis: null,
    activeQueryId: null,
    activeWindowIndex: 0,
    error: null,
  };
}

export function buildSubmittedQueries(
  queryText: string,
  queryIntent: QueryIntent,
  includePresets: boolean,
): QueryDefinition[] {
  const trimmed = queryText.trim();
  if (!trimmed) return [];
  const primary: QueryDefinition = {
    id: queryIntent === "custom" ? "custom_primary" : queryIntent,
    intent: queryIntent,
    query: trimmed,
  };
  if (!includePresets) return [primary];
  const extras = presets.filter((preset) => preset.intent !== queryIntent);
  return [primary, ...extras];
}

export function toErrorState(err: LumaeApiException | Error): AnalysisErrorState {
  if ("code" in err && typeof (err as LumaeApiException).code === "string") {
    const apiErr = err as LumaeApiException;
    return {
      code: apiErr.code,
      message: apiErr.message,
      retryable: apiErr.retryable,
      cancelled: apiErr.cancelled,
      detailCode: apiErr.detailCode,
    };
  }
  return {
    code: "UNKNOWN_ERROR",
    message: err.message || "Unexpected error occurred.",
    retryable: true,
  };
}

export type WorkflowAction =
  | { type: "SET_MODE"; mode: "mock" | "real" }
  | { type: "SET_SCENARIO"; scenario: MockScenario }
  | { type: "SET_QUERY"; text: string; presetId?: string | null; intent?: QueryIntent }
  | { type: "SET_INTENT"; intent: QueryIntent }
  | { type: "SET_INCLUDE_PRESETS"; include: boolean }
  | { type: "VIDEO_VALIDATING" }
  | { type: "VIDEO_READY"; video: SelectedVideo }
  | { type: "VIDEO_INVALID"; error: AnalysisErrorState }
  | { type: "VIDEO_REMOVED" }
  | { type: "RUN_STARTED"; runId: number }
  | { type: "RUN_PROCESSING"; runId: number }
  | { type: "RUN_SUCCEEDED"; runId: number; analysis: AnalysisResponse }
  | { type: "RUN_FAILED"; runId: number; error: AnalysisErrorState }
  | { type: "RUN_CANCELLED"; runId: number }
  | { type: "SELECT_QUERY"; queryId: string }
  | { type: "SELECT_WINDOW"; index: number }
  | { type: "RESET" };

export function workflowReducer(state: AnalysisWorkflowState, action: WorkflowAction): AnalysisWorkflowState {
  switch (action.type) {
    case "SET_MODE":
      return {
        ...state,
        mode: action.mode,
        analysis: null,
        error: null,
        status: state.video ? "ready" : "idle",
      };
    case "SET_SCENARIO":
      return { ...state, scenario: action.scenario };
    case "SET_QUERY":
      return {
        ...state,
        queryText: action.text,
        selectedPresetId: action.presetId === undefined ? null : action.presetId,
        queryIntent: action.intent ?? state.queryIntent,
        error: state.error?.code === "INVALID_QUERY" ? null : state.error,
      };
    case "SET_INTENT":
      return { ...state, queryIntent: action.intent };
    case "SET_INCLUDE_PRESETS":
      return { ...state, includePresets: action.include };
    case "VIDEO_VALIDATING":
      return {
        ...state,
        status: "validating",
        error: null,
        analysis: null,
      };
    case "VIDEO_READY":
      return {
        ...state,
        status: "ready",
        video: action.video,
        analysis: null,
        activeQueryId: null,
        activeWindowIndex: 0,
        error: null,
      };
    case "VIDEO_INVALID":
      return {
        ...state,
        status: "error",
        video: null,
        analysis: null,
        error: action.error,
      };
    case "VIDEO_REMOVED":
      return {
        ...state,
        status: "idle",
        video: null,
        analysis: null,
        activeQueryId: null,
        activeWindowIndex: 0,
        error: null,
      };
    case "RUN_STARTED":
      return {
        ...state,
        activeRunId: action.runId,
        status: "uploading",
        error: null,
        analysis: null,
      };
    case "RUN_PROCESSING":
      if (action.runId !== state.activeRunId) return state;
      return { ...state, status: "processing" };
    case "RUN_SUCCEEDED":
      if (action.runId !== state.activeRunId) return state;
      return {
        ...state,
        status: "success",
        analysis: action.analysis,
        activeQueryId: action.analysis.predictions[0]?.queryId ?? null,
        activeWindowIndex: 0,
        error: null,
      };
    case "RUN_FAILED":
      if (action.runId !== state.activeRunId) return state;
      return {
        ...state,
        status: "error",
        error: action.error,
      };
    case "RUN_CANCELLED":
      if (action.runId !== state.activeRunId) return state;
      return {
        ...state,
        status: "cancelled",
        error: {
          code: "UNKNOWN_ERROR",
          message: "Analysis was cancelled by user.",
          retryable: true,
          cancelled: true,
        },
      };
    case "SELECT_QUERY":
      return {
        ...state,
        activeQueryId: action.queryId,
        activeWindowIndex: 0,
      };
    case "SELECT_WINDOW":
      return {
        ...state,
        activeWindowIndex: Math.max(0, action.index),
      };
    case "RESET":
      return createInitialWorkflowState(state.mode);
    default:
      return state;
  }
}
