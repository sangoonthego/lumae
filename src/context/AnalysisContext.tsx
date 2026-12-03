"use client";

import React, { createContext, useCallback, useContext, useEffect, useMemo, useReducer, useRef, useState } from "react";
import {
  DEFAULT_MAX_VIDEO_DURATION_SECONDS,
  MAX_UPLOAD_BYTES,
  type AnalysisResponse,
  type MockScenario,
  type ModelInfoResponse,
  type QueryIntent,
  type QueryPrediction,
  type TemporalWindow,
} from "@/lib/analysisTypes";
import {
  analyzeVideo,
  defaultAppMode,
  getModelInfo,
  loadBundledSampleVideo,
  LumaeApiException,
} from "@/lib/lumaeApi";
import {
  buildSubmittedQueries,
  createInitialWorkflowState,
  toErrorState,
  workflowReducer,
  type AnalysisErrorState,
  type AnalysisLifecycleStatus,
  type SelectedVideo,
} from "@/lib/analysisMachine";

interface AnalysisContextType {
  mode: "mock" | "real";
  scenario: MockScenario;
  status: AnalysisLifecycleStatus;
  video: SelectedVideo | null;
  queryText: string;
  queryIntent: QueryIntent;
  selectedPresetId: string | null;
  includePresets: boolean;
  modelInfo: ModelInfoResponse | null;
  modelError: AnalysisErrorState | null;
  analysis: AnalysisResponse | null;
  activePrediction: QueryPrediction | null;
  activeWindow: TemporalWindow | null;
  activeWindowIndex: number;
  error: AnalysisErrorState | null;
  maxDurationSeconds: number;
  maxUploadBytes: number;
  setMode: (mode: "mock" | "real") => void;
  setScenario: (scenario: MockScenario) => void;
  setQueryText: (text: string) => void;
  selectPresetQuery: (presetId: string, text: string, intent: QueryIntent) => void;
  setQueryIntent: (intent: QueryIntent) => void;
  setIncludePresets: (include: boolean) => void;
  uploadCustomVideo: (file: File) => Promise<boolean>;
  loadSampleDemo: (preset?: { text: string; intent: QueryIntent; presetId?: string | null }) => Promise<boolean>;
  removeVideo: () => void;
  startAnalysis: () => Promise<AnalysisResponse | null>;
  cancelAnalysis: () => void;
  selectQueryPrediction: (queryId: string) => void;
  selectWindowIndex: (index: number) => void;
  resetAnalysis: () => void;
  refreshModelInfo: () => void;
}

const AnalysisContext = createContext<AnalysisContextType | null>(null);

function probeBrowserVideoMetadata(objectUrl: string, timeoutMs = 6_000): Promise<{ durationSeconds: number; width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const tempVideo = document.createElement("video");
    tempVideo.preload = "metadata";
    tempVideo.muted = true;
    let settled = false;

    const cleanup = () => {
      clearTimeout(timer);
      tempVideo.onloadedmetadata = null;
      tempVideo.onerror = null;
      tempVideo.removeAttribute("src");
      tempVideo.load();
    };

    const fail = (message: string) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new LumaeApiException("UNSUPPORTED_VIDEO", message, false));
    };

    const timer = setTimeout(() => {
      fail("Timed out reading MP4 metadata. Confirm the file is a valid browser-playable MP4.");
    }, timeoutMs);

    tempVideo.onloadedmetadata = () => {
      if (settled) return;
      const duration = tempVideo.duration;
      const width = tempVideo.videoWidth;
      const height = tempVideo.videoHeight;
      if (!Number.isFinite(duration) || duration <= 0 || width <= 0 || height <= 0) {
        fail("Could not read valid duration or dimensions from this MP4 file.");
        return;
      }
      settled = true;
      cleanup();
      resolve({ durationSeconds: duration, width, height });
    };

    tempVideo.onerror = () => {
      fail("Browser could not decode this MP4 video. Upload a standard H.264 MP4 file.");
    };

    tempVideo.src = objectUrl;
  });
}

export function AnalysisProvider({ children }: { children: React.ReactNode }) {
  const [state, dispatch] = useReducer(workflowReducer, undefined, () => createInitialWorkflowState(defaultAppMode()));
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [modelError, setModelError] = useState<AnalysisErrorState | null>(null);
  const [modelRefreshToken, setModelRefreshToken] = useState(0);

  const uploadSeqRef = useRef(0);
  const runSeqRef = useRef(0);
  const activeAbortRef = useRef<AbortController | null>(null);
  const activeObjectUrlRef = useRef<string | null>(null);

  const maxDurationSeconds = modelInfo?.model.maxVideoDurationSeconds ?? DEFAULT_MAX_VIDEO_DURATION_SECONDS;

  const revokeObjectUrl = useCallback((url: string | null) => {
    if (url && url.startsWith("blob:")) {
      URL.revokeObjectURL(url);
    }
  }, []);

  // Cleanup any in-flight request or ObjectURL when provider unmounts.
  useEffect(() => {
    return () => {
      activeAbortRef.current?.abort();
      revokeObjectUrl(activeObjectUrlRef.current);
      activeObjectUrlRef.current = null;
    };
  }, [revokeObjectUrl]);

  // Fetch model metadata & QVHighlights benchmark whenever mode changes or refresh requested.
  useEffect(() => {
    const controller = new AbortController();
    void getModelInfo({ mode: state.mode, signal: controller.signal })
      .then((info) => {
        if (!controller.signal.aborted) {
          setModelInfo(info);
          setModelError(null);
        }
      })
      .catch((caught: unknown) => {
        if (!controller.signal.aborted) {
          const apiErr = caught instanceof LumaeApiException
            ? caught
            : new LumaeApiException("MODEL_UNAVAILABLE", "Could not fetch model metadata.", true);
          setModelInfo(null);
          setModelError(toErrorState(apiErr));
        }
      });
    return () => controller.abort();
  }, [state.mode, modelRefreshToken]);

  const cancelInFlightRun = useCallback(() => {
    if (activeAbortRef.current) {
      activeAbortRef.current.abort();
      activeAbortRef.current = null;
    }
  }, []);

  const ingestVideoFile = useCallback(
    async (file: File, isSample: boolean): Promise<boolean> => {
      cancelInFlightRun();
      const mySeq = ++uploadSeqRef.current;

      if (!file.name.toLowerCase().endsWith(".mp4") && !file.type.includes("mp4")) {
        dispatch({
          type: "VIDEO_INVALID",
          error: { code: "UNSUPPORTED_VIDEO", message: "Please upload an MP4 video file.", retryable: false },
        });
        return false;
      }

      if (file.size === 0) {
        dispatch({
          type: "VIDEO_INVALID",
          error: { code: "UNSUPPORTED_VIDEO", message: "Selected MP4 file is empty.", retryable: false },
        });
        return false;
      }

      if (file.size > MAX_UPLOAD_BYTES) {
        dispatch({
          type: "VIDEO_INVALID",
          error: {
            code: "UNSUPPORTED_VIDEO",
            detailCode: "VIDEO_TOO_LARGE",
            message: `Video exceeds the ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MiB upload limit.`,
            retryable: false,
          },
        });
        return false;
      }

      dispatch({ type: "VIDEO_VALIDATING" });
      const newUrl = URL.createObjectURL(file);

      try {
        const meta = await probeBrowserVideoMetadata(newUrl);
        if (mySeq !== uploadSeqRef.current) {
          revokeObjectUrl(newUrl);
          return false;
        }
        if (meta.durationSeconds > maxDurationSeconds && !(state.mode === "mock" && state.scenario === "video_too_long")) {
          revokeObjectUrl(newUrl);
          dispatch({
            type: "VIDEO_INVALID",
            error: {
              code: "VIDEO_TOO_LONG",
              message: `Video duration (${meta.durationSeconds.toFixed(1)}s) exceeds the ${maxDurationSeconds} second model limit.`,
              retryable: false,
            },
          });
          return false;
        }

        revokeObjectUrl(activeObjectUrlRef.current);
        activeObjectUrlRef.current = newUrl;
        dispatch({
          type: "VIDEO_READY",
          video: {
            file,
            objectUrl: newUrl,
            filename: file.name,
            durationSeconds: meta.durationSeconds,
            width: meta.width,
            height: meta.height,
            codec: "h264",
            fileSizeBytes: file.size,
            isSample,
          },
        });
        return true;
      } catch (caught: unknown) {
        revokeObjectUrl(newUrl);
        if (mySeq !== uploadSeqRef.current) return false;
        const errState = caught instanceof Error
          ? toErrorState(caught)
          : { code: "UNSUPPORTED_VIDEO", message: "Could not read video metadata.", retryable: false };
        dispatch({ type: "VIDEO_INVALID", error: errState });
        return false;
      }
    },
    [cancelInFlightRun, maxDurationSeconds, revokeObjectUrl, state.mode, state.scenario],
  );

  const uploadCustomVideo = useCallback((file: File) => ingestVideoFile(file, false), [ingestVideoFile]);

  const loadSampleDemo = useCallback(
    async (preset?: { text: string; intent: QueryIntent; presetId?: string | null }): Promise<boolean> => {
      try {
        const file = await loadBundledSampleVideo("/mock/perfume_ad.mp4", "perfume_ad.mp4");
        const ok = await ingestVideoFile(file, true);
        if (ok) {
          dispatch({
            type: "SET_QUERY",
            text: preset?.text ?? "The creator demonstrates how the product works.",
            presetId: preset?.presetId ?? "demo",
            intent: preset?.intent ?? "demo_moment",
          });
        }
        return ok;
      } catch (caught: unknown) {
        const err = caught instanceof Error ? toErrorState(caught) : { code: "UNKNOWN_ERROR", message: "Bundled sample video is unavailable.", retryable: false };
        dispatch({ type: "VIDEO_INVALID", error: err });
        return false;
      }
    },
    [ingestVideoFile],
  );

  const removeVideo = useCallback(() => {
    uploadSeqRef.current += 1;
    cancelInFlightRun();
    revokeObjectUrl(activeObjectUrlRef.current);
    activeObjectUrlRef.current = null;
    dispatch({ type: "VIDEO_REMOVED" });
  }, [cancelInFlightRun, revokeObjectUrl]);

  const startAnalysis = useCallback(async (): Promise<AnalysisResponse | null> => {
    if (state.status === "uploading" || state.status === "processing") {
      return null;
    }
    if (!state.video) {
      dispatch({
        type: "RUN_FAILED",
        runId: state.activeRunId,
        error: { code: "UNSUPPORTED_VIDEO", message: "Select or upload an MP4 video before analyzing.", retryable: false },
      });
      return null;
    }
    const queries = buildSubmittedQueries(state.queryText, state.queryIntent, state.includePresets);
    if (!queries.length) {
      dispatch({
        type: "RUN_FAILED",
        runId: state.activeRunId,
        error: { code: "INVALID_QUERY", message: "Describe the moment you want to locate.", retryable: false },
      });
      return null;
    }

    cancelInFlightRun();
    const runId = ++runSeqRef.current;
    const controller = new AbortController();
    activeAbortRef.current = controller;
    dispatch({ type: "RUN_STARTED", runId });

    const stageTimer = window.setTimeout(() => {
      dispatch({ type: "RUN_PROCESSING", runId });
    }, 150);

    try {
      const response = await analyzeVideo({
        video: state.video.file,
        queries,
        videoMetadata: {
          durationSeconds: state.video.durationSeconds,
          width: state.video.width,
          height: state.video.height,
          codec: state.video.codec,
        },
        maxVideoDurationSeconds: maxDurationSeconds,
        maxUploadBytes: MAX_UPLOAD_BYTES,
        mode: state.mode,
        scenario: state.scenario,
        signal: controller.signal,
      });
      clearTimeout(stageTimer);
      if (runId !== runSeqRef.current) return null;
      activeAbortRef.current = null;
      dispatch({ type: "RUN_SUCCEEDED", runId, analysis: response });
      return response;
    } catch (caught: unknown) {
      clearTimeout(stageTimer);
      if (runId !== runSeqRef.current) return null;
      activeAbortRef.current = null;
      if (caught instanceof LumaeApiException && caught.cancelled) {
        dispatch({ type: "RUN_CANCELLED", runId });
        return null;
      }
      const errState = caught instanceof Error
        ? toErrorState(caught)
        : { code: "UNKNOWN_ERROR", message: "Analysis failed unexpectedly.", retryable: true };
      dispatch({ type: "RUN_FAILED", runId, error: errState });
      return null;
    }
  }, [
    cancelInFlightRun,
    maxDurationSeconds,
    state.activeRunId,
    state.includePresets,
    state.mode,
    state.queryIntent,
    state.queryText,
    state.scenario,
    state.status,
    state.video,
  ]);

  const cancelAnalysis = useCallback(() => {
    if (activeAbortRef.current) {
      activeAbortRef.current.abort();
      activeAbortRef.current = null;
    }
    dispatch({ type: "RUN_CANCELLED", runId: runSeqRef.current });
  }, []);

  const resetAnalysis = useCallback(() => {
    uploadSeqRef.current += 1;
    cancelInFlightRun();
    revokeObjectUrl(activeObjectUrlRef.current);
    activeObjectUrlRef.current = null;
    dispatch({ type: "RESET" });
  }, [cancelInFlightRun, revokeObjectUrl]);

  const setMode = useCallback(
    (mode: "mock" | "real") => {
      cancelInFlightRun();
      dispatch({ type: "SET_MODE", mode });
    },
    [cancelInFlightRun],
  );

  const setScenario = useCallback((scenario: MockScenario) => dispatch({ type: "SET_SCENARIO", scenario }), []);
  const setQueryText = useCallback((text: string) => dispatch({ type: "SET_QUERY", text, presetId: null }), []);
  const selectPresetQuery = useCallback(
    (presetId: string, text: string, intent: QueryIntent) => dispatch({ type: "SET_QUERY", text, presetId, intent }),
    [],
  );
  const setQueryIntent = useCallback((intent: QueryIntent) => dispatch({ type: "SET_INTENT", intent }), []);
  const setIncludePresets = useCallback((include: boolean) => dispatch({ type: "SET_INCLUDE_PRESETS", include }), []);
  const selectQueryPrediction = useCallback((queryId: string) => dispatch({ type: "SELECT_QUERY", queryId }), []);
  const selectWindowIndex = useCallback((index: number) => dispatch({ type: "SELECT_WINDOW", index }), []);
  const refreshModelInfo = useCallback(() => setModelRefreshToken((n) => n + 1), []);

  const activePrediction = useMemo<QueryPrediction | null>(() => {
    if (!state.analysis || !state.analysis.predictions.length) return null;
    return state.analysis.predictions.find((p) => p.queryId === state.activeQueryId) ?? state.analysis.predictions[0];
  }, [state.analysis, state.activeQueryId]);

  const activeWindow = useMemo<TemporalWindow | null>(() => {
    if (!activePrediction || !activePrediction.windows.length) return null;
    return activePrediction.windows[state.activeWindowIndex] ?? activePrediction.windows[0];
  }, [activePrediction, state.activeWindowIndex]);

  const value = useMemo<AnalysisContextType>(
    () => ({
      mode: state.mode,
      scenario: state.scenario,
      status: state.status,
      video: state.video,
      queryText: state.queryText,
      queryIntent: state.queryIntent,
      selectedPresetId: state.selectedPresetId,
      includePresets: state.includePresets,
      modelInfo,
      modelError,
      analysis: state.analysis,
      activePrediction,
      activeWindow,
      activeWindowIndex: state.activeWindowIndex,
      error: state.error,
      maxDurationSeconds,
      maxUploadBytes: MAX_UPLOAD_BYTES,
      setMode,
      setScenario,
      setQueryText,
      selectPresetQuery,
      setQueryIntent,
      setIncludePresets,
      uploadCustomVideo,
      loadSampleDemo,
      removeVideo,
      startAnalysis,
      cancelAnalysis,
      selectQueryPrediction,
      selectWindowIndex,
      resetAnalysis,
      refreshModelInfo,
    }),
    [
      state,
      modelInfo,
      modelError,
      activePrediction,
      activeWindow,
      maxDurationSeconds,
      setMode,
      setScenario,
      setQueryText,
      selectPresetQuery,
      setQueryIntent,
      setIncludePresets,
      uploadCustomVideo,
      loadSampleDemo,
      removeVideo,
      startAnalysis,
      cancelAnalysis,
      selectQueryPrediction,
      selectWindowIndex,
      resetAnalysis,
      refreshModelInfo,
    ],
  );

  return <AnalysisContext.Provider value={value}>{children}</AnalysisContext.Provider>;
}

export function useAnalysis(): AnalysisContextType {
  const ctx = useContext(AnalysisContext);
  if (!ctx) throw new Error("useAnalysis must be used within an AnalysisProvider");
  return ctx;
}
