/* eslint-disable @typescript-eslint/no-require-imports -- Node's built-in test runner executes this CommonJS file. */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');

const cache = new Map();
function loadTypeScript(relativePath) {
  const filename = path.resolve(__dirname, '..', relativePath);
  if (cache.has(filename)) return cache.get(filename).exports;
  const source = fs.readFileSync(filename, 'utf8');
  const javascript = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
  const loaded = { exports: {} };
  cache.set(filename, loaded);
  const localRequire = request => request.startsWith('.')
    ? loadTypeScript(path.join(path.dirname(relativePath), `${request}.ts`))
    : require(request);
  new Function('require', 'module', 'exports', 'process', javascript)(localRequire, loaded, loaded.exports, process);
  return loaded.exports;
}

const { presets, MAX_UPLOAD_BYTES } = loadTypeScript('src/lib/analysisTypes.ts');
const { mockModelInfoWire, createMockAnalysisWire } = loadTypeScript('src/lib/mockAnalysis.ts');
const {
  parseTemporalWindow,
  parseAnalysisResponse,
  parseModelInfoResponse,
  parseLumaeApiError,
  getModelInfo,
  analyzeVideo,
  resolveApiEndpoint,
} = loadTypeScript('src/lib/lumaeApi.ts');
const {
  normalizeSaliency,
  saliencyPoints,
  selectPrediction,
  visibleTimelineWindows,
  formatTimestamp,
  buildDurationTicks,
  clampPercentage,
} = loadTypeScript('src/lib/analysisView.ts');
const {
  createInitialWorkflowState,
  workflowReducer,
  buildSubmittedQueries,
  toErrorState,
} = loadTypeScript('src/lib/analysisMachine.ts');
const {
  upstreamApiBase,
  upstreamAuthHeaders,
  verifyProxyClientAuth,
  checkProxyContentLength,
} = loadTypeScript('src/lib/serverProxy.ts');

const videoMetadata = { durationSeconds: 30, width: 1280, height: 720, codec: 'h264' };
const sampleFile = new File(['sample'], 'sample.mp4', { type: 'video/mp4' });
const request = scenario => ({ video: { filename: sampleFile.name, ...videoMetadata }, queries: presets, scenario });

test('TemporalWindow parser accepts named fields and rejects tuples and invalid ranges', () => {
  assert.deepEqual(parseTemporalWindow({ start: 7.7, end: 15.46, confidence: 0.9275 }), { start: 7.7, end: 15.46, confidence: 0.9275 });
  assert.throws(() => parseTemporalWindow([7.7, 15.46, 0.9275]), error => error.code === 'MALFORMED_RESPONSE');
  assert.throws(() => parseTemporalWindow({ start: 5, end: 4, confidence: 0.5 }), error => error.code === 'MALFORMED_RESPONSE');
});

test('ModelInfoResponse parser owns the complete benchmark independently of analysis', () => {
  const info = parseModelInfoResponse(mockModelInfoWire);
  const backendManifest = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../backend/manifests/model_manifest.json'), 'utf8'));
  assert.equal(parseModelInfoResponse(backendManifest).model.id, info.model.id);
  assert.equal(info.schemaVersion, '1.0');
  assert.equal(info.model.stage, 'baseline');
  assert.equal(info.benchmark.MR_R1_0_5, 53.23);
  assert.equal(info.benchmark.MR_mAP_0_5, 54.8);
  assert.equal(info.benchmark.HL_VeryGood_mAP, 35.51);
  assert.throws(() => parseModelInfoResponse({ ...mockModelInfoWire, benchmark: {} }), error => error.code === 'MALFORMED_RESPONSE');
  assert.throws(() => parseModelInfoResponse({ ...mockModelInfoWire, schema_version: '2.0' }), error => error.code === 'MALFORMED_RESPONSE');
});

test('AnalysisResponse parsing preserves raw saliency, nullable Hook, and model provenance', () => {
  const analysis = parseAnalysisResponse(createMockAnalysisWire(request('standard')));
  assert.equal(analysis.schemaVersion, '1.0');
  assert.equal(analysis.interpretation.hook.provenance, 'HEURISTIC');
  assert.equal(analysis.interpretation.hook.candidate, null);
  assert.equal(analysis.interpretation.demoMoment.provenance, 'MODEL_OUTPUT');
  assert.equal(analysis.interpretation.coreActionRegion.provenance, 'DERIVED');
  assert.equal(analysis.predictions[1].windows[0].confidence, 0.9275);
  assert.deepEqual(analysis.predictions[1].rawSaliencyScores.slice(0, 3), [-0.8359, -0.4944, 0.2634]);
  assert.equal('benchmark' in analysis, false);
  assert.throws(() => parseAnalysisResponse({ schema_version: '1.0', predictions: [] }), error => error.code === 'MALFORMED_RESPONSE');
});

test('normalization, timestamp formatting, dynamic ticks, and clamping handle arbitrary durations', () => {
  const raw = [-0.8359, -0.4944, 0.2634];
  const before = [...raw];
  const normalized = normalizeSaliency(raw);
  assert.deepEqual(raw, before);
  assert.equal(normalized[0], 0);
  assert.equal(normalized[2], 1);
  assert.deepEqual(normalizeSaliency([-2, -2, -2]), [0, 0, 0]);
  const analysis = parseAnalysisResponse(createMockAnalysisWire(request('standard')));
  assert.equal(saliencyPoints(analysis.predictions[1])[1].raw, -0.4944);
  assert.equal(saliencyPoints(analysis.predictions[1])[1].time, 2);

  assert.equal(formatTimestamp(90), '01:30');
  assert.equal(formatTimestamp(5.4, true), '00:05.4');
  assert.deepEqual(buildDurationTicks(90, 4), [0, 30, 60, 90]);
  assert.equal(clampPercentage(142), 100);
  assert.equal(clampPercentage(-5), 0);
});

test('query selection changes active prediction and timeline while benchmark stays model-level', () => {
  const info = parseModelInfoResponse(mockModelInfoWire);
  const analysis = parseAnalysisResponse(createMockAnalysisWire(request('standard')));
  assert.equal(selectPrediction(analysis, 'demo').windows[0].start, 7.7);
  assert.equal(selectPrediction(analysis, 'result').windows[0].start, 8);
  assert.equal(visibleTimelineWindows(analysis).length, 2);
  assert.equal(visibleTimelineWindows(analysis).some(item => item.prediction.queryId === 'hook'), false);
  assert.equal(info.benchmark.MR_mAP, 30.58);
});

test('mock scenarios use one validated API path and distinct videos produce distinct scaled results', async () => {
  const info = await getModelInfo({ mode: 'mock' });
  assert.equal(info.model.id, 'moment-detr-clip-baseline');
  const shortVideo = new File(['short'], 'short_ad.mp4', { type: 'video/mp4' });
  const longVideo = new File(['long'], 'long_ad.mp4', { type: 'video/mp4' });
  const resShort = await analyzeVideo({
    video: shortVideo,
    videoMetadata: { durationSeconds: 10, width: 720, height: 1280, codec: 'h264' },
    queries: [{ id: 'q1', intent: 'demo_moment', query: 'Demo in short ad' }],
    mode: 'mock',
    scenario: 'standard',
  });
  const resLong = await analyzeVideo({
    video: longVideo,
    videoMetadata: { durationSeconds: 40, width: 1920, height: 1080, codec: 'h264' },
    queries: [{ id: 'q2', intent: 'benefit_moment', query: 'Benefit in long ad' }],
    mode: 'mock',
    scenario: 'confident_hook',
  });
  assert.equal(resShort.video.filename, 'short_ad.mp4');
  assert.equal(resLong.video.filename, 'long_ad.mp4');
  assert.notEqual(resShort.predictions[0].windows[0].start, resLong.predictions[0].windows[0].start);
  assert.equal(resShort.interpretation.hook.candidate, null);
  assert.equal(resLong.interpretation.hook.candidate.confidence, 0.8421);

  const empty = await analyzeVideo({ video: sampleFile, videoMetadata, queries: presets, mode: 'mock', scenario: 'no_predictions' });
  assert.equal(empty.predictions.every(prediction => prediction.windows.length === 0), true);
  await assert.rejects(analyzeVideo({ video: sampleFile, videoMetadata, queries: presets, mode: 'mock', scenario: 'video_too_long' }), error => error.code === 'VIDEO_TOO_LONG');
  await assert.rejects(analyzeVideo({ video: sampleFile, videoMetadata, queries: presets, mode: 'mock', scenario: 'malformed_response' }), error => error.code === 'MALFORMED_RESPONSE');
});

test('API error schema, detail_code, upload size limit, and local validation have stable codes', async () => {
  const parsed = parseLumaeApiError({ schema_version: '1.0', error: { code: 'UNSUPPORTED_VIDEO', message: 'Too big', retryable: false, detail_code: 'VIDEO_TOO_LARGE' } });
  assert.equal(parsed.error.code, 'UNSUPPORTED_VIDEO');
  assert.equal(parsed.error.detailCode, 'VIDEO_TOO_LARGE');
  assert.throws(() => parseLumaeApiError({ schema_version: '1.0', error: { code: 'NEW_ERROR', message: 'x', retryable: false } }), error => error.code === 'MALFORMED_RESPONSE');
  await assert.rejects(analyzeVideo({ video: sampleFile, videoMetadata: { ...videoMetadata, durationSeconds: 151 }, queries: presets, mode: 'mock' }), error => error.code === 'VIDEO_TOO_LONG');
  await assert.rejects(analyzeVideo({ video: sampleFile, videoMetadata, queries: [], mode: 'mock' }), error => error.code === 'INVALID_QUERY');
  // Client upload size guard matching backend limit
  await assert.rejects(
    analyzeVideo({ video: sampleFile, videoMetadata, queries: presets, maxUploadBytes: 2, mode: 'mock' }),
    error => error.code === 'UNSUPPORTED_VIDEO' && error.detailCode === 'VIDEO_TOO_LARGE',
  );
  assert.equal(MAX_UPLOAD_BYTES, 150 * 1024 * 1024);
});

test('real transport uses v1 URLs, validates protocol, supports server proxy, and decodes without mock fallback', async () => {
  const oldFetch = global.fetch;
  const oldBase = process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL;
  const oldProxy = process.env.NEXT_PUBLIC_LUMAE_USE_PROXY;
  const calls = [];
  process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL = 'https://example.test';
  global.fetch = async (url, init) => {
    calls.push({ url, init });
    return Response.json(url.endsWith('/model') ? mockModelInfoWire : createMockAnalysisWire(request('standard')));
  };
  try {
    await getModelInfo({ mode: 'real' });
    await analyzeVideo({ video: sampleFile, videoMetadata, queries: presets, mode: 'real' });
    assert.deepEqual(calls.map(call => call.url), ['https://example.test/api/v1/model', 'https://example.test/api/v1/analyze']);
    assert.equal(calls[1].init.body.get('video').name, 'sample.mp4');
    assert.equal(JSON.parse(calls[1].init.body.get('queries'))[1].id, 'demo');

    // Protocol validation rejects javascript: URLs
    process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL = 'javascript:alert(1)';
    assert.throws(() => resolveApiEndpoint('/api/v1/model'), error => error.code === 'MODEL_UNAVAILABLE');

    // Same-origin proxy resolution when NEXT_PUBLIC_LUMAE_USE_PROXY=true
    delete process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL;
    process.env.NEXT_PUBLIC_LUMAE_USE_PROXY = 'true';
    assert.equal(resolveApiEndpoint('/api/v1/analyze'), '/api/lumae/analyze');
  } finally {
    global.fetch = oldFetch;
    if (oldBase === undefined) delete process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL;
    else process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL = oldBase;
    if (oldProxy === undefined) delete process.env.NEXT_PUBLIC_LUMAE_USE_PROXY;
    else process.env.NEXT_PUBLIC_LUMAE_USE_PROXY = oldProxy;
  }
});

test('real transport distinguishes user cancellation from timeout and never falls back to mock', async () => {
  const oldFetch = global.fetch;
  const oldBase = process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL;
  const oldTimeout = process.env.NEXT_PUBLIC_LUMAE_ANALYSIS_TIMEOUT_MS;
  process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL = 'https://example.test';
  process.env.NEXT_PUBLIC_LUMAE_ANALYSIS_TIMEOUT_MS = '10';
  try {
    global.fetch = async () => { throw new TypeError('network unavailable'); };
    await assert.rejects(getModelInfo({ mode: 'real' }), error => error.code === 'MODEL_UNAVAILABLE');

    global.fetch = (_url, init) => new Promise((_resolve, reject) => {
      init.signal.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
    });
    // Timeout produces ANALYSIS_TIMEOUT with cancelled=false
    await assert.rejects(
      analyzeVideo({ video: sampleFile, videoMetadata, queries: presets, mode: 'real' }),
      error => error.code === 'ANALYSIS_TIMEOUT' && error.cancelled === false,
    );

    // Explicit user AbortSignal produces cancelled=true (NOT ANALYSIS_TIMEOUT)
    process.env.NEXT_PUBLIC_LUMAE_ANALYSIS_TIMEOUT_MS = '5000';
    const userAbort = new AbortController();
    const promise = analyzeVideo({ video: sampleFile, videoMetadata, queries: presets, mode: 'real', signal: userAbort.signal });
    userAbort.abort();
    await assert.rejects(promise, error => error.cancelled === true && error.code !== 'ANALYSIS_TIMEOUT');
  } finally {
    global.fetch = oldFetch;
    if (oldBase === undefined) delete process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL;
    else process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL = oldBase;
    if (oldTimeout === undefined) delete process.env.NEXT_PUBLIC_LUMAE_ANALYSIS_TIMEOUT_MS;
    else process.env.NEXT_PUBLIC_LUMAE_ANALYSIS_TIMEOUT_MS = oldTimeout;
  }
});

test('active workflow state machine starts empty, rejects stale responses, and preserves retry/reset semantics', () => {
  let state = createInitialWorkflowState('real');
  assert.equal(state.status, 'idle');
  assert.equal(state.video, null);

  // Build queries cleanly
  const queries = buildSubmittedQueries('Bottle close-up', 'custom', true);
  assert.equal(queries[0].id, 'custom_primary');
  assert.equal(queries.length, 4);

  // Start run 1, then supersede with run 2; stale run 1 result must be ignored.
  state = workflowReducer(state, { type: 'RUN_STARTED', runId: 1 });
  assert.equal(state.status, 'uploading');
  state = workflowReducer(state, { type: 'RUN_STARTED', runId: 2 });
  const staleAnalysis = parseAnalysisResponse(createMockAnalysisWire(request('standard')));
  state = workflowReducer(state, { type: 'RUN_SUCCEEDED', runId: 1, analysis: staleAnalysis });
  assert.equal(state.analysis, null);
  assert.equal(state.status, 'uploading');

  // Run 2 succeeds
  state = workflowReducer(state, { type: 'RUN_PROCESSING', runId: 2 });
  assert.equal(state.status, 'processing');
  const freshAnalysis = parseAnalysisResponse(createMockAnalysisWire(request('confident_hook')));
  state = workflowReducer(state, { type: 'RUN_SUCCEEDED', runId: 2, analysis: freshAnalysis });
  assert.equal(state.status, 'success');
  assert.equal(state.analysis.analysisId, 'analysis_demo_confident_hook');
  assert.equal(state.activeQueryId, 'hook');

  // Cancellation state vs error state
  state = workflowReducer(state, { type: 'RUN_STARTED', runId: 3 });
  state = workflowReducer(state, { type: 'RUN_CANCELLED', runId: 3 });
  assert.equal(state.status, 'cancelled');
  assert.equal(state.error.cancelled, true);

  assert.equal(toErrorState(new Error('boom')).code, 'UNKNOWN_ERROR');
});

test('server proxy helper attaches server-only bearer token, enforces client auth and 413 upload cap, and rejects invalid URLs', () => {
  const oldBase = process.env.LUMAE_API_BASE_URL;
  const oldPub = process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL;
  const oldToken = process.env.LUMAE_API_TOKEN;
  const oldClientToken = process.env.LUMAE_PROXY_CLIENT_TOKEN;
  try {
    process.env.LUMAE_API_BASE_URL = 'http://127.0.0.1:8000/';
    process.env.LUMAE_API_TOKEN = 'server-secret';
    assert.equal(upstreamApiBase(), 'http://127.0.0.1:8000');
    assert.deepEqual(upstreamAuthHeaders(), { Authorization: 'Bearer server-secret' });

    // Optional front-door client token check
    process.env.LUMAE_PROXY_CLIENT_TOKEN = 'frontdoor-xyz';
    const denied = verifyProxyClientAuth(new Request('http://localhost:3000/api/lumae/analyze', { method: 'POST' }));
    assert.equal(denied.status, 401);
    const allowed = verifyProxyClientAuth(
      new Request('http://localhost:3000/api/lumae/analyze', {
        method: 'POST',
        headers: { 'X-LUMAE-Client-Token': 'frontdoor-xyz' },
      }),
    );
    assert.equal(allowed, null);

    // Proxy Content-Length upload limit (413)
    const tooBig = checkProxyContentLength(
      new Request('http://localhost:3000/api/lumae/analyze', {
        method: 'POST',
        headers: { 'Content-Length': String(200 * 1024 * 1024) },
      }),
    );
    assert.equal(tooBig.status, 413);
    const okSize = checkProxyContentLength(
      new Request('http://localhost:3000/api/lumae/analyze', {
        method: 'POST',
        headers: { 'Content-Length': '1024' },
      }),
    );
    assert.equal(okSize, null);

    process.env.LUMAE_API_BASE_URL = 'ftp://invalid.local';
    delete process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL;
    assert.equal(upstreamApiBase(), null);
  } finally {
    if (oldBase === undefined) delete process.env.LUMAE_API_BASE_URL;
    else process.env.LUMAE_API_BASE_URL = oldBase;
    if (oldPub === undefined) delete process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL;
    else process.env.NEXT_PUBLIC_LUMAE_API_BASE_URL = oldPub;
    if (oldToken === undefined) delete process.env.LUMAE_API_TOKEN;
    else process.env.LUMAE_API_TOKEN = oldToken;
    if (oldClientToken === undefined) delete process.env.LUMAE_PROXY_CLIENT_TOKEN;
    else process.env.LUMAE_PROXY_CLIENT_TOKEN = oldClientToken;
  }
});

test('active UI source files have zero references to removed mockData.ts and use canonical lumaeApi', () => {
  const ctxSource = fs.readFileSync(path.resolve(__dirname, '../src/context/AnalysisContext.tsx'), 'utf8');
  assert.equal(ctxSource.includes('@/lib/lumaeApi'), true);
  assert.equal(ctxSource.includes('mockData'), false);
  assert.equal(fs.existsSync(path.resolve(__dirname, '../src/lib/mockData.ts')), false);
});
