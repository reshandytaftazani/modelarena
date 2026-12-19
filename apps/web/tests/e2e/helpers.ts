import { spawn, ChildProcess, execSync } from "child_process";
import * as fs from "fs";
import * as path from "path";
import * as os from "os";
import * as net from "net";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const REPO_ROOT = path.resolve(__dirname, "../../../../");

export function getFreePort(): Promise<number> {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.listen(0, "127.0.0.1", () => {
      const port = (srv.address() as net.AddressInfo).port;
      srv.close(() => resolve(port));
    });
  });
}

export function generateCsv(
  rows: number,
  fn: (i: number) => { [key: string]: string | number },
): string {
  const sample = fn(0);
  const headers = Object.keys(sample);
  const lines = [headers.join(",")];
  for (let i = 0; i < rows; i++) {
    const r = fn(i);
    lines.push(headers.map((h) => r[h]).join(","));
  }
  return lines.join("\n") + "\n";
}

export function generate100RowRegressionCsv(): string {
  const lines = ["x,target"];
  for (let i = 0; i < 100; i++) {
    lines.push(`${i},${i * 2}`);
  }
  return lines.join("\n") + "\n";
}

export function stopProcessTree(proc: ChildProcess | null): void {
  if (!proc || !proc.pid) return;
  try {
    if (process.platform === "win32") {
      execSync(`taskkill /pid ${proc.pid} /T /F`, { stdio: "ignore" });
    } else {
      proc.kill("SIGKILL");
    }
  } catch {
    // Already stopped
  }
}

export function cleanupTempDir(dir: string): void {
  if (dir && fs.existsSync(dir)) {
    try {
      fs.rmSync(dir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error if file handle is releasing
    }
  }
}

export interface ApiServerHandle {
  process: ChildProcess;
  port: number;
  baseUrl: string;
  token: string;
  homeDir: string;
}

export async function startApiServer(prefix: string): Promise<ApiServerHandle> {
  const homeDir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;

  const apiProcess = spawn(
    "uv",
    [
      "run",
      "--locked",
      "--no-sync",
      "python",
      "-m",
      "apps.api.server",
      "--port",
      String(port),
      "--ui-origin",
      "http://localhost:5173",
      "--ui-origin",
      "http://127.0.0.1:5173",
    ],
    {
      cwd: REPO_ROOT,
      env: { ...process.env, MODELARENA_HOME: homeDir },
      stdio: ["pipe", "pipe", "pipe"],
    },
  );

  let token = "";
  apiProcess.stdout?.on("data", (chunk: Buffer) => {
    const match = chunk.toString().match(/Session token:\s*([A-Za-z0-9_-]+)/);
    if (match) {
      token = match[1];
    }
  });

  apiProcess.stderr?.on("data", (chunk: Buffer) => {
    const msg = chunk.toString();
    if (!msg.includes("INFO:")) {
      console.error("API stderr:", msg);
    }
  });

  const start = Date.now();
  while (!token && Date.now() - start < 35000) {
    await new Promise((r) => setTimeout(r, 50));
  }
  if (!token) {
    stopProcessTree(apiProcess);
    throw new Error("Failed to capture session token from backend server.");
  }

  let ready = false;
  const readyStart = Date.now();
  while (!ready && Date.now() - readyStart < 25000) {
    try {
      const res = await fetch(`${baseUrl}/health`, {
        headers: { "X-ModelArena-Token": token },
      });
      if (res.status === 200) {
        ready = true;
        break;
      }
    } catch {
      // wait for server
    }
    await new Promise((r) => setTimeout(r, 50));
  }
  if (!ready) {
    stopProcessTree(apiProcess);
    throw new Error("API server did not respond within 25 seconds.");
  }

  return { process: apiProcess, port, baseUrl, token, homeDir };
}

export async function startWorkerAndWait(
  homeDir: string,
  apiBaseUrl: string,
  token: string,
): Promise<ChildProcess> {
  const freeMemGiB = os.freemem() / (1024 * 1024 * 1024);
  if (freeMemGiB < 5.5) {
    throw new Error(
      `close other applications: the real worker setup needs at least 5.5 GiB available RAM (current free: ${freeMemGiB.toFixed(2)} GiB)`,
    );
  }

  const workerProcess = spawn(
    "uv",
    ["run", "--locked", "--no-sync", "python", "-m", "apps.api.workers.runner"],
    {
      cwd: REPO_ROOT,
      env: { ...process.env, MODELARENA_HOME: homeDir },
      stdio: ["pipe", "pipe", "pipe"],
    },
  );

  workerProcess.stderr?.on("data", (chunk: Buffer) => {
    const msg = chunk.toString();
    if (!msg.includes("INFO:")) {
      console.error("Worker stderr:", msg);
    }
  });

  let online = false;
  const start = Date.now();
  while (!online && Date.now() - start < 30000) {
    try {
      const res = await fetch(`${apiBaseUrl}/health`, {
        headers: { "X-ModelArena-Token": token },
      });
      if (res.status === 200) {
        const body = await res.json();
        if (body.worker === "available") {
          online = true;
          break;
        }
      }
    } catch {
      // wait
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  if (!online) {
    stopProcessTree(workerProcess);
    throw new Error("Worker failed to register online presence within 30 seconds.");
  }
  return workerProcess;
}
