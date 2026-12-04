/**
 * Zero-dependency LUMAE development launcher (`npm run dev:full`).
 *
 * - Reads `.env.local` and `backend/.env` without extra npm packages.
 * - Detects remote backend configuration (skips redundant local backend when targeting remote GPU).
 * - Checks port conflicts upfront before spawning child processes.
 * - Waits for backend `/health` readiness before starting Next.js (fail-fast if backend crashes).
 * - Guarantees owned child-process tree cleanup on SIGINT/SIGTERM/exit (including Windows `taskkill /T`).
 */

import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const LOCAL_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);

function parseDotenv(filePath) {
  if (!fs.existsSync(filePath)) return {};
  const out = {};
  for (const rawLine of fs.readFileSync(filePath, "utf8").split(/\r?\n/)) {
    let line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    if (line.startsWith("export ")) line = line.slice(7).trim();
    const eq = line.indexOf("=");
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    let val = line.slice(eq + 1).trim();
    if (val.length >= 2 && val[0] === val[val.length - 1] && (val[0] === '"' || val[0] === "'")) {
      val = val.slice(1, -1);
    }
    out[key] = val;
  }
  return out;
}

function checkPortFree(host, port) {
  return new Promise((resolve) => {
    const server = net.createServer();
    server.once("error", () => resolve(false));
    server.once("listening", () => {
      server.close(() => resolve(true));
    });
    server.listen(port, host);
  });
}

function probeHealth(url) {
  return new Promise((resolve) => {
    const req = http.get(url, { timeout: 2000 }, (res) => {
      let body = "";
      res.on("data", (chunk) => {
        body += chunk;
      });
      res.on("end", () => {
        try {
          const parsed = JSON.parse(body);
          resolve({ status: res.statusCode || 0, ready: Boolean(parsed.ready), body: parsed });
        } catch {
          resolve({ status: res.statusCode || 0, ready: false, body: null });
        }
      });
    });
    req.on("error", () => resolve({ status: 0, ready: false, body: null }));
    req.on("timeout", () => {
      req.destroy();
      resolve({ status: 0, ready: false, body: null });
    });
  });
}

function prefixStream(stream, tag, writer) {
  let buf = "";
  stream.on("data", (chunk) => {
    buf += chunk.toString();
    const lines = buf.split(/\r?\n/);
    buf = lines.pop() ?? "";
    for (const line of lines) {
      writer.write(`[${tag}] ${line}\n`);
    }
  });
  stream.on("end", () => {
    if (buf) writer.write(`[${tag}] ${buf}\n`);
  });
}

function killChildTree(child) {
  if (!child || child.pid == null || child.exitCode !== null) return;
  try {
    if (process.platform === "win32") {
      spawnSync("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore" });
    } else {
      child.kill("SIGTERM");
    }
  } catch {
    // Best-effort cleanup
  }
}

async function waitForBackendReady(healthUrl, backendProc, timeoutMs = 90_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (backendProc.exitCode !== null) {
      throw new Error(`Backend exited prematurely with code ${backendProc.exitCode}. Run \`npm run doctor\` to diagnose.`);
    }
    const probe = await probeHealth(healthUrl);
    if (probe.status === 200 && probe.ready) {
      return probe.body;
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`Timed out after ${Math.round(timeoutMs / 1000)}s waiting for backend readiness at ${healthUrl}.`);
}

async function main() {
  const args = new Set(process.argv.slice(2));
  const checkOnly = args.has("--check-only");
  const feEnv = { ...parseDotenv(path.join(REPO_ROOT, ".env.local")), ...process.env };
  const beEnv = { ...parseDotenv(path.join(REPO_ROOT, "backend", ".env")), ...process.env };

  const backendBase = (feEnv.LUMAE_API_BASE_URL || feEnv.NEXT_PUBLIC_LUMAE_API_BASE_URL || "http://127.0.0.1:8000").trim();
  let isRemote = false;
  let backendPort = Number(beEnv.LUMAE_API_PORT || 8000);
  try {
    const parsed = new URL(backendBase);
    isRemote = !LOCAL_HOSTS.has(parsed.hostname.toLowerCase());
    if (!isRemote && parsed.port) backendPort = Number(parsed.port);
  } catch {
    // Keep defaults; doctor/backend validator will surface invalid URLs clearly
  }
  const frontendPort = Number(process.env.PORT || 3000);

  const feFree = await checkPortFree("127.0.0.1", frontendPort);
  if (!feFree) {
    console.error(`[launcher] Port ${frontendPort} is already in use. Stop the existing frontend server or set PORT.`);
    process.exit(2);
  }

  if (!isRemote) {
    const beFree = await checkPortFree("127.0.0.1", backendPort);
    if (!beFree) {
      console.error(
        `[launcher] Backend port ${backendPort} is already in use. Stop the existing process or set LUMAE_API_PORT in backend/.env.`,
      );
      process.exit(2);
    }
  }

  if (checkOnly) {
    console.log(
      JSON.stringify({
        ok: true,
        isRemote,
        frontendPort,
        backendPort,
        backendBase,
      }),
    );
    return;
  }

  const children = [];
  let shuttingDown = false;
  const shutdown = (exitCode = 0) => {
    if (shuttingDown) return;
    shuttingDown = true;
    for (const child of children) {
      killChildTree(child);
    }
    process.exit(exitCode);
  };

  process.on("SIGINT", () => shutdown(0));
  process.on("SIGTERM", () => shutdown(0));
  process.on("exit", () => {
    for (const child of children) killChildTree(child);
  });

  if (isRemote) {
    console.log(`[launcher] Remote backend configured (${backendBase}); starting Next.js frontend only.`);
  } else {
    const pythonCmd = process.env.LUMAE_PYTHON || "python";
    console.log(`[launcher] Starting local Python backend on http://127.0.0.1:${backendPort}...`);
    const backend = spawn(pythonCmd, [path.join(REPO_ROOT, "backend", "scripts", "run_backend.py")], {
      cwd: REPO_ROOT,
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });
    children.push(backend);
    prefixStream(backend.stdout, "backend", process.stdout);
    prefixStream(backend.stderr, "backend", process.stderr);

    try {
      const health = await waitForBackendReady(`http://127.0.0.1:${backendPort}/health`, backend);
      console.log(
        `[launcher] Backend READY (device=${health?.device ?? "unknown"}, model=${health?.model_id ?? "unknown"}).`,
      );
    } catch (err) {
      console.error(`[launcher] ${err instanceof Error ? err.message : String(err)}`);
      shutdown(1);
      return;
    }

    backend.on("exit", (code) => {
      if (!shuttingDown) {
        console.error(`[launcher] Backend process exited unexpectedly (code=${code}); shutting down frontend.`);
        shutdown(code || 1);
      }
    });
  }

  console.log(`[launcher] Starting Next.js frontend on http://localhost:${frontendPort}...`);
  const nextBin = path.join(REPO_ROOT, "node_modules", "next", "dist", "bin", "next");
  const frontend = spawn(process.execPath, [nextBin, "dev", "--port", String(frontendPort)], {
    cwd: REPO_ROOT,
    stdio: ["ignore", "pipe", "pipe"],
    windowsHide: true,
  });
  children.push(frontend);
  prefixStream(frontend.stdout, "frontend", process.stdout);
  prefixStream(frontend.stderr, "frontend", process.stderr);

  frontend.on("exit", (code) => {
    if (!shuttingDown) {
      console.log(`[launcher] Frontend exited (code=${code}); shutting down owned child processes.`);
      shutdown(code || 0);
    }
  });
}

main().catch((err) => {
  console.error(`[launcher] Fatal error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
