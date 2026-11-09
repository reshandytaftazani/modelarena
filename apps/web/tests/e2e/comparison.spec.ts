import { test, expect } from "@playwright/test";
import { spawn, ChildProcess, execSync } from "child_process";
import * as fs from "fs";
import * as path from "path";
import * as os from "os";
import * as net from "net";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function getFreePort(): Promise<number> {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.listen(0, "127.0.0.1", () => {
      const port = (srv.address() as net.AddressInfo).port;
      srv.close(() => resolve(port));
    });
  });
}

function generate100RowRegressionCsv(): string {
  const lines = ["x,target"];
  for (let i = 0; i < 100; i++) {
    lines.push(`${i},${i * 2}`);
  }
  return lines.join("\n") + "\n";
}

let apiProcess: ChildProcess | null = null;
let workerProcess: ChildProcess | null = null;
let apiPort: number = 0;
let apiBaseUrl: string = "";
let sessionToken: string = "";
let tempModelArenaHome: string = "";

test.beforeAll(async () => {
  test.setTimeout(60000);

  // Set MODELARENA_HOME to a temporary directory under %TEMP%
  tempModelArenaHome = fs.mkdtempSync(
    path.join(os.tmpdir(), "modelarena-e2e-comparison-temp-"),
  );
  console.log("E2E MODELARENA_HOME:", tempModelArenaHome);

  apiPort = await getFreePort();
  apiBaseUrl = `http://127.0.0.1:${apiPort}`;

  const repoRoot = path.resolve(__dirname, "../../../../");

  // Start API server
  apiProcess = spawn(
    "uv",
    [
      "run",
      "--locked",
      "--no-sync",
      "python",
      "-m",
      "apps.api.server",
      "--port",
      String(apiPort),
      "--ui-origin",
      "http://localhost:5173",
      "--ui-origin",
      "http://127.0.0.1:5173",
    ],
    {
      cwd: repoRoot,
      env: {
        ...process.env,
        MODELARENA_HOME: tempModelArenaHome,
      },
      stdio: ["pipe", "pipe", "pipe"],
    },
  );

  let tokenFound = false;
  apiProcess.stdout?.on("data", (chunk: Buffer) => {
    const text = chunk.toString();
    const match = text.match(/Session token:\s*([A-Za-z0-9_-]+)/);
    if (match) {
      sessionToken = match[1];
      tokenFound = true;
    }
  });

  apiProcess.stderr?.on("data", (chunk: Buffer) => {
    const msg = chunk.toString();
    if (!msg.includes("INFO:")) {
      console.error("API stderr:", msg);
    }
  });

  const start = Date.now();
  while (!tokenFound && Date.now() - start < 35000) {
    await new Promise((r) => setTimeout(r, 100));
  }

  if (!sessionToken) {
    throw new Error("Failed to capture session token from backend server.");
  }

  let ready = false;
  const readyStart = Date.now();
  while (!ready && Date.now() - readyStart < 25000) {
    try {
      const res = await fetch(`${apiBaseUrl}/health`, {
        headers: { "X-ModelArena-Token": sessionToken },
      });
      if (res.status === 200) {
        ready = true;
        break;
      }
    } catch {
      // wait for server
    }
    await new Promise((r) => setTimeout(r, 150));
  }

  if (!ready) {
    throw new Error("API server did not respond within 25 seconds.");
  }
  console.log("API server running in", tempModelArenaHome);
});

test.afterAll(async () => {
  if (workerProcess && workerProcess.pid) {
    try {
      if (process.platform === "win32") {
        execSync(`taskkill /pid ${workerProcess.pid} /T /F`);
      } else {
        workerProcess.kill("SIGKILL");
      }
    } catch {
      // Already stopped
    }
    workerProcess = null;
  }

  if (apiProcess && apiProcess.pid) {
    try {
      if (process.platform === "win32") {
        execSync(`taskkill /pid ${apiProcess.pid} /T /F`);
      } else {
        apiProcess.kill("SIGKILL");
      }
    } catch {
      // Already stopped
    }
    apiProcess = null;
  }

  if (tempModelArenaHome && fs.existsSync(tempModelArenaHome)) {
    try {
      fs.rmSync(tempModelArenaHome, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  }
});

test.describe("D24a: Mocked Leaderboard Tests", () => {
  test("(T3) [MOCKED] unranked/failed candidate shows the backend reason and is not ranked", async ({
    page,
  }) => {
    const testJobId = "00000000-0000-0000-0000-000000000031";
    const testExpId = "00000000-0000-0000-0000-000000000032";
    const failedCandidateId = "00000000-0000-0000-0000-000000000033";
    const dummyCandidateId = "00000000-0000-0000-0000-000000000034";

    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: testExpId,
          kind: "cv",
          state: "completed",
          cancel_requested: false,
          stage: "completed",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    await page.route(
      `**/api/v1/experiments/${testExpId}/leaderboard`,
      async (route) => {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            experiment_id: testExpId,
            job_id: testJobId,
            primary_metric: "rmse",
            direction: "minimize",
            partition: "cross_validation_training",
            ranked: [
              {
                candidate_id: dummyCandidateId,
                family: "dummy",
                mean: 1.25,
                std: 0.05,
                mean_fit_seconds: 0.02,
                baseline_delta: 0.0,
                tied: false,
              },
            ],
            unranked: [
              {
                candidate_id: failedCandidateId,
                family: "mlp",
                mean: null,
                std: null,
                mean_fit_seconds: null,
                baseline_delta: null,
                tied: false,
              },
            ],
          },
        });
      },
    );

    await page.route(
      `**/api/v1/candidates/${failedCandidateId}`,
      async (route) => {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            candidate_id: failedCandidateId,
            task: "regression",
            family: "mlp",
            model_seed: 42,
            split_sha256: "split-manifest-digest",
            primary_metric: "rmse",
            direction: "minimize",
            expected_fold_indices: [0, 1, 2, 3, 4],
            folds: [
              {
                fold_index: 0,
                validation_row_ids: [1, 2, 3],
                status: "failed",
                metrics: null,
                fit_seconds: 0.12,
                score_seconds: 0.0,
                error: "fold_execution_failed",
              },
            ],
            summary: [
              {
                name: "rmse",
                mean: null,
                std: null,
                sample_count: 0,
                reason: "incomplete_folds",
              },
            ],
            total_seconds: 0.12,
            run_config: null,
            diagnostics: null,
            eligible: false,
          },
        });
      },
    );

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(page.locator("#ranked-candidates-table")).toBeVisible();

    // Verify mlp is NOT in ranked table
    await expect(
      page.locator("#ranked-candidates-table [data-family='mlp']"),
    ).not.toBeVisible();

    // Verify mlp IS in unranked table
    await expect(page.locator("#unranked-candidates-section")).toBeVisible();
    await expect(
      page.locator("[data-testid='unranked-row-mlp']"),
    ).toBeVisible();

    // Verify backend reason is shown honestly
    await expect(page.locator("#unranked-reason-mlp")).toHaveText(
      "fold_execution_failed",
    );

    // Verify null is shown honestly for mean/std
    await expect(
      page.locator("[data-testid='unranked-row-mlp']"),
    ).toContainText("null");
  });

  test("(T4) [MOCKED] tied entries marked tied", async ({ page }) => {
    const testJobId = "00000000-0000-0000-0000-000000000041";
    const testExpId = "00000000-0000-0000-0000-000000000042";

    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: testExpId,
          kind: "cv",
          state: "completed",
          cancel_requested: false,
          stage: "completed",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    await page.route(
      `**/api/v1/experiments/${testExpId}/leaderboard`,
      async (route) => {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            experiment_id: testExpId,
            job_id: testJobId,
            primary_metric: "rmse",
            direction: "minimize",
            partition: "cross_validation_training",
            ranked: [
              {
                candidate_id: "c-ridge",
                family: "ridge",
                mean: 0.5,
                std: 0.05,
                mean_fit_seconds: 0.1,
                baseline_delta: 0.3,
                tied: true,
              },
              {
                candidate_id: "c-rf",
                family: "random_forest",
                mean: 0.5,
                std: 0.05,
                mean_fit_seconds: 0.15,
                baseline_delta: 0.3,
                tied: true,
              },
              {
                candidate_id: "c-dummy",
                family: "dummy",
                mean: 0.8,
                std: 0.02,
                mean_fit_seconds: 0.01,
                baseline_delta: 0.0,
                tied: false,
              },
            ],
            unranked: [],
          },
        });
      },
    );

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(page.locator("#ranked-candidates-table")).toBeVisible();

    // Verify ridge and random_forest are marked tied
    await expect(page.locator("#tied-badge-ridge")).toBeVisible();
    await expect(page.locator("#tied-badge-ridge")).toHaveText("Tied");

    await expect(page.locator("#tied-badge-random_forest")).toBeVisible();
    await expect(page.locator("#tied-badge-random_forest")).toHaveText("Tied");

    // Verify dummy is NOT marked tied
    await expect(page.locator("#tied-badge-dummy")).not.toBeVisible();
  });

  test("(T5) [MOCKED] job_id null -> empty state", async ({ page }) => {
    const testJobId = "00000000-0000-0000-0000-000000000051";
    const testExpId = "00000000-0000-0000-0000-000000000052";

    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: testExpId,
          kind: "cv",
          state: "completed",
          cancel_requested: false,
          stage: "completed",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    await page.route(
      `**/api/v1/experiments/${testExpId}/leaderboard`,
      async (route) => {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            experiment_id: testExpId,
            job_id: null,
            primary_metric: "rmse",
            direction: "minimize",
            partition: "cross_validation_training",
            ranked: [],
            unranked: [],
          },
        });
      },
    );

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();

    // Verify empty state is displayed, not zeros
    await expect(page.locator("#leaderboard-empty-state")).toBeVisible();
    await expect(page.locator("#leaderboard-empty-state")).toContainText(
      "No completed CV run available for this experiment.",
    );

    // Verify table is NOT rendered
    await expect(page.locator("#ranked-candidates-table")).not.toBeVisible();
  });

  test("(T6) [MOCKED] a leaderboard response from a different experiment_id than the one in the URL is NOT displayed (show an error)", async ({
    page,
  }) => {
    const testJobId = "00000000-0000-0000-0000-000000000061";
    const testExpId = "00000000-0000-0000-0000-000000000062";
    const differentExpId = "99999999-9999-9999-9999-999999999999";

    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: testExpId,
          kind: "cv",
          state: "completed",
          cancel_requested: false,
          stage: "completed",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    await page.route(
      `**/api/v1/experiments/${testExpId}/leaderboard`,
      async (route) => {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            experiment_id: differentExpId,
            job_id: testJobId,
            primary_metric: "rmse",
            direction: "minimize",
            partition: "cross_validation_training",
            ranked: [
              {
                candidate_id: "c-other",
                family: "ridge",
                mean: 0.1,
                std: 0.01,
                mean_fit_seconds: 0.05,
                baseline_delta: 0.2,
                tied: false,
              },
            ],
            unranked: [],
          },
        });
      },
    );

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    // Verify error is shown
    await expect(
      page.locator("#leaderboard-experiment-mismatch-error"),
    ).toBeVisible();
    await expect(
      page.locator("#leaderboard-experiment-mismatch-error"),
    ).toContainText("Experiment ID mismatch");

    // Verify leaderboard table is NOT displayed
    await expect(page.locator("#ranked-candidates-table")).not.toBeVisible();
  });

  test("(F1) [MOCKED] token change during pending leaderboard fetch initiates replacement and obsolete response cannot overwrite", async ({
    page,
  }) => {
    test.setTimeout(30000);
    const testJobId = "00000000-0000-0000-0000-000000000071";
    const testExpId = "00000000-0000-0000-0000-000000000072";
    const initialToken = "initial-token-11111111";
    const newToken = "new-token-22222222";

    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: testExpId,
          kind: "cv",
          state: "completed",
          cancel_requested: false,
          stage: "completed",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    let delayedInitialPromiseResolve: (() => void) | null = null;
    const delayedInitialPromise = new Promise<void>((resolve) => {
      delayedInitialPromiseResolve = resolve;
    });

    let initialRequestReceived = false;
    let newRequestReceived = false;

    await page.route(
      `**/api/v1/experiments/${testExpId}/leaderboard`,
      async (route) => {
        const reqToken = route.request().headers()["x-modelarena-token"];
        if (reqToken === initialToken) {
          initialRequestReceived = true;
          // Hold the initial request until released by test
          await delayedInitialPromise;
          await route.fulfill({
            status: 200,
            contentType: "application/json",
            json: {
              experiment_id: testExpId,
              job_id: testJobId,
              primary_metric: "rmse",
              direction: "minimize",
              partition: "cross_validation_training",
              ranked: [
                {
                  candidate_id: "c-obsolete-mlp",
                  family: "mlp",
                  mean: 0.99,
                  std: 0.1,
                  mean_fit_seconds: 0.5,
                  baseline_delta: 0.9,
                  tied: false,
                },
              ],
              unranked: [],
            },
          });
        } else if (reqToken === newToken) {
          newRequestReceived = true;
          await route.fulfill({
            status: 200,
            contentType: "application/json",
            json: {
              experiment_id: testExpId,
              job_id: testJobId,
              primary_metric: "rmse",
              direction: "minimize",
              partition: "cross_validation_training",
              ranked: [
                {
                  candidate_id: "c-ridge-new",
                  family: "ridge",
                  mean: 0.25,
                  std: 0.02,
                  mean_fit_seconds: 0.1,
                  baseline_delta: 0.05,
                  tied: false,
                },
              ],
              unranked: [],
            },
          });
        } else {
          await route.continue();
        }
      },
    );

    try {
      await page.goto(
        `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(initialToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
      );

      // Initial request is sent and held pending: leaderboard loading state is visible
      await expect(page.locator("#leaderboard-loading")).toBeVisible();
      expect(initialRequestReceived).toBe(true);

      // Change #token-input to newToken to trigger a replacement request with the new token
      await page.locator("#token-input").fill(newToken);

      // Replacement request with newToken must arrive, render the leaderboard, and end loading
      await expect(page.locator("#cv-leaderboard-card")).toBeVisible({
        timeout: 10000,
      });
      await expect(page.locator("#leaderboard-loading")).not.toBeVisible({
        timeout: 10000,
      });
      await expect(page.locator("#ranked-candidates-table")).toBeVisible();
      await expect(
        page.locator("#ranked-candidates-table [data-family='ridge']"),
      ).toBeVisible();
      expect(newRequestReceived).toBe(true);

      // Release obsolete initial response and verify it cannot overwrite current results
      delayedInitialPromiseResolve!();
      await page.waitForTimeout(500);

      await expect(
        page.locator("#ranked-candidates-table [data-family='ridge']"),
      ).toBeVisible();
      await expect(
        page.locator("#ranked-candidates-table [data-family='mlp']"),
      ).not.toBeVisible();
    } finally {
      delayedInitialPromiseResolve?.();
    }
  });

  test("(F1-whitespace) [MOCKED] whitespace-only token edit during pending leaderboard fetch does not strand request", async ({
    page,
  }) => {
    test.setTimeout(30000);
    const testJobId = "00000000-0000-0000-0000-000000000091";
    const testExpId = "00000000-0000-0000-0000-000000000092";
    const initialToken = "initial-token-ws";

    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: testExpId,
          kind: "cv",
          state: "completed",
          cancel_requested: false,
          stage: "completed",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    let delayedPromiseResolve: (() => void) | null = null;
    const delayedPromise = new Promise<void>((resolve) => {
      delayedPromiseResolve = resolve;
    });

    let initialRequestReceived = false;

    await page.route(
      `**/api/v1/experiments/${testExpId}/leaderboard`,
      async (route) => {
        initialRequestReceived = true;
        await delayedPromise;
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            experiment_id: testExpId,
            job_id: testJobId,
            primary_metric: "rmse",
            direction: "minimize",
            partition: "cross_validation_training",
            ranked: [
              {
                candidate_id: "c-ridge-ws",
                family: "ridge",
                mean: 0.35,
                std: 0.03,
                mean_fit_seconds: 0.12,
                baseline_delta: 0.1,
                tied: false,
              },
            ],
            unranked: [],
          },
        });
      },
    );

    try {
      await page.goto(
        `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(initialToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
      );

      // Verify request started and loading is visible
      await expect(page.locator("#leaderboard-loading")).toBeVisible();
      expect(initialRequestReceived).toBe(true);

      // Append a trailing space to #token-input while request is pending
      await page.locator("#token-input").fill(`${initialToken} `);

      // Release response
      delayedPromiseResolve!();

      // Assert loading ends and the expected table renders without an error
      await expect(page.locator("#leaderboard-loading")).not.toBeVisible({
        timeout: 10000,
      });
      await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
      await expect(page.locator("#ranked-candidates-table")).toBeVisible();
      await expect(
        page.locator("#ranked-candidates-table [data-family='ridge']"),
      ).toBeVisible();
      await expect(page.locator("#ranked-delta-ridge")).toHaveText("+0.1000");
      await expect(page.locator("#leaderboard-error-alert")).not.toBeVisible();
    } finally {
      delayedPromiseResolve?.();
    }
  });

  test("(F2) [MOCKED] non-dummy candidate with zero baseline delta displays 0.0000 without baseline label", async ({
    page,
  }) => {
    const testJobId = "00000000-0000-0000-0000-000000000081";
    const testExpId = "00000000-0000-0000-0000-000000000082";

    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: testExpId,
          kind: "cv",
          state: "completed",
          cancel_requested: false,
          stage: "completed",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    await page.route(
      `**/api/v1/experiments/${testExpId}/leaderboard`,
      async (route) => {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            experiment_id: testExpId,
            job_id: testJobId,
            primary_metric: "rmse",
            direction: "minimize",
            partition: "cross_validation_training",
            ranked: [
              {
                candidate_id: "c-ridge-zero",
                family: "ridge",
                mean: 0.5,
                std: 0.02,
                mean_fit_seconds: 0.1,
                baseline_delta: 0.0,
                tied: false,
              },
              {
                candidate_id: "c-dummy-zero",
                family: "dummy",
                mean: 0.5,
                std: 0.02,
                mean_fit_seconds: 0.01,
                baseline_delta: 0.0,
                tied: false,
              },
            ],
            unranked: [],
          },
        });
      },
    );

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(page.locator("#ranked-candidates-table")).toBeVisible();

    // Assert ridge displays exactly "0.0000" and dummy displays exactly "0.0000 (baseline)"
    await expect(page.locator("#ranked-delta-ridge")).toHaveText("0.0000");
    await expect(page.locator("#ranked-delta-dummy")).toHaveText(
      "0.0000 (baseline)",
    );
  });
});

test.describe("D24a: Real Worker Leaderboard Tests", () => {
  let sharedExperimentId = "";
  let sharedJobId = "";
  const recordedRequests: Array<{ url: string; method: string }> = [];

  test.beforeAll(async ({ browser }) => {
    test.setTimeout(240000);

    // Free-RAM precondition: fail loudly if < 6.5 GiB
    const freeMemBytes = os.freemem();
    const freeMemGiB = freeMemBytes / (1024 * 1024 * 1024);
    if (freeMemGiB < 6.5) {
      throw new Error(
        `close other applications: the real worker setup needs at least 6.5 GiB available RAM (current free: ${freeMemGiB.toFixed(2)} GiB)`,
      );
    }

    const repoRoot = path.resolve(__dirname, "../../../../");

    // Start REAL worker in the same temporary MODELARENA_HOME
    workerProcess = spawn(
      "uv",
      ["run", "--locked", "python", "-m", "apps.api.workers.runner"],
      {
        cwd: repoRoot,
        env: {
          ...process.env,
          MODELARENA_HOME: tempModelArenaHome,
        },
        stdio: ["pipe", "pipe", "pipe"],
      },
    );

    workerProcess.stderr?.on("data", (chunk: Buffer) => {
      const msg = chunk.toString();
      if (!msg.includes("INFO:")) {
        console.error("Worker stderr:", msg);
      }
    });

    // Wait for worker presence to be available in /health
    let workerOnline = false;
    const workerStart = Date.now();
    while (!workerOnline && Date.now() - workerStart < 30000) {
      try {
        const res = await fetch(`${apiBaseUrl}/health`, {
          headers: { "X-ModelArena-Token": sessionToken },
        });
        if (res.status === 200) {
          const body = await res.json();
          if (body.worker === "available") {
            workerOnline = true;
            break;
          }
        }
      } catch {
        // wait
      }
      await new Promise((r) => setTimeout(r, 200));
    }

    if (!workerOnline) {
      throw new Error(
        "Worker failed to register online presence within 30 seconds.",
      );
    }
    console.log("REAL worker running and online in", tempModelArenaHome);

    // Run ONE real completed CV experiment on 100-row regression CSV
    const setupPage = await browser.newPage();
    setupPage.on("request", (req) => {
      recordedRequests.push({ url: req.url(), method: req.method() });
    });

    const csvContent = generate100RowRegressionCsv();
    const filePath = path.join(tempModelArenaHome, "real_cv_fixture.csv");
    fs.writeFileSync(filePath, csvContent);

    await setupPage.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}`,
    );

    await setupPage.locator("#check-health-button").click();
    await expect(setupPage.locator("text=Storage Status:")).toBeVisible();

    await setupPage.locator("#dataset-file-input").setInputFiles(filePath);
    await setupPage.locator("#upload-button").click();
    await expect(setupPage.locator("#structural-preview-card")).toBeVisible();

    await setupPage.locator("#target-select").selectOption("target");
    await setupPage.locator("#task-select").selectOption("regression");
    await setupPage.locator("#submit-config-button").click();
    await expect(setupPage.locator("#training-profile-card")).toBeVisible();
    await expect(setupPage.locator("#experiment-config-card")).toBeVisible();

    await setupPage.locator("#enqueue-experiment-button").click();
    await expect(setupPage.locator("#enqueued-experiment-card")).toBeVisible();

    sharedJobId = (
      await setupPage.locator("#enqueued-job-id").innerText()
    ).trim();
    sharedExperimentId = (
      await setupPage.locator("#enqueued-experiment-id").innerText()
    ).trim();

    expect(sharedJobId.length).toBeGreaterThan(0);
    expect(sharedExperimentId.length).toBeGreaterThan(0);

    // Wait for the job to complete
    await expect(setupPage.locator("#enqueued-job-state")).toHaveText(
      "completed",
      { timeout: 120000 },
    );

    // Wait for CV leaderboard to render
    await expect(setupPage.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(setupPage.locator("#ranked-candidates-table")).toBeVisible();

    await setupPage.close();
    console.log(
      `[REAL WORKER SETUP] Completed experiment ${sharedExperimentId}, job ${sharedJobId}`,
    );
  });

  test("(T1) REAL: order of ranked entries equals the backend response order; mean/std shown equal the response", async ({
    page,
  }) => {
    test.setTimeout(60000);

    // Fetch the ground-truth leaderboard directly from backend API
    const res = await fetch(
      `${apiBaseUrl}/api/v1/experiments/${sharedExperimentId}/leaderboard`,
      {
        headers: { "X-ModelArena-Token": sessionToken },
      },
    );
    expect(res.status).toBe(200);
    const backendLeaderboard = await res.json();

    expect(backendLeaderboard.ranked.length).toBeGreaterThan(0);
    const expectedFamilies = backendLeaderboard.ranked.map(
      (r: any) => r.family,
    );

    // Navigate to the completed experiment
    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${sharedJobId}&experimentId=${sharedExperimentId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(page.locator("#ranked-candidates-table")).toBeVisible();

    const rows = page.locator("#ranked-candidates-table tbody tr");
    const count = await rows.count();
    expect(count).toBe(backendLeaderboard.ranked.length);

    // Verify order of ranked entries matches backend response order exactly
    for (let i = 0; i < count; i++) {
      const family = await rows.nth(i).getAttribute("data-family");
      expect(family).toBe(expectedFamilies[i]);

      const expectedMean = backendLeaderboard.ranked[i].mean;
      const expectedStd = backendLeaderboard.ranked[i].std;

      // Verify displayed mean and std
      const metricText = await page
        .locator(`#ranked-metric-${family}`)
        .innerText();
      expect(metricText).toContain(expectedMean.toFixed(4));
      expect(metricText).toContain(expectedStd.toFixed(4));

      // Verify raw data attributes match exact backend numbers
      const rawMean = await rows.nth(i).getAttribute("data-raw-mean");
      const rawStd = await rows.nth(i).getAttribute("data-raw-std");
      expect(parseFloat(rawMean!)).toBeCloseTo(expectedMean, 4);
      expect(parseFloat(rawStd!)).toBeCloseTo(expectedStd, 4);
    }
  });

  test("(T2) REAL: partition label and direction shown; no request other than the allowed routes is made and none refers to holdout", async ({
    page,
  }) => {
    test.setTimeout(60000);

    const t2Requests: Array<{ url: string; method: string }> = [];
    page.on("request", (req) => {
      t2Requests.push({ url: req.url(), method: req.method() });
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${sharedJobId}&experimentId=${sharedExperimentId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();

    // Verify partition label is cross_validation_training
    await expect(page.locator("#leaderboard-partition")).toBeVisible();
    await expect(page.locator("#leaderboard-partition")).toHaveText(
      "cross_validation_training",
    );

    // Verify direction is shown and explains what "better" means (regression -> minimize -> lower is better)
    await expect(page.locator("#leaderboard-direction")).toBeVisible();
    await expect(page.locator("#leaderboard-direction")).toContainText(
      "minimize",
    );
    await expect(page.locator("#leaderboard-direction")).toContainText(
      "lower is better",
    );

    // Audit all recorded requests from both the real CV execution and this test navigation
    const allRequests = [...recordedRequests, ...t2Requests];
    expect(allRequests.length).toBeGreaterThan(0);

    // Allowed backend API patterns:
    // health, datasets, configurations, profile, experiments, jobs GET, leaderboard GET, candidates GET
    const allowedApiRegexes = [
      /\/health$/,
      /\/api\/v1\/datasets$/,
      /\/api\/v1\/datasets\/[^/]+\/configurations$/,
      /\/api\/v1\/configurations\/[^/]+\/profile$/,
      /\/api\/v1\/experiments$/,
      /\/api\/v1\/experiments\/[^/]+\/jobs$/,
      /\/api\/v1\/jobs\/[^/]+$/,
      /\/api\/v1\/experiments\/[^/]+\/leaderboard$/,
      /\/api\/v1\/candidates\/[^/]+$/,
    ];

    for (const req of allRequests) {
      const url = req.url;

      // STRICT REQUIREMENT: No request anywhere refers to holdout
      expect(url.toLowerCase()).not.toContain("holdout");

      // For backend API requests, ensure they match only allowed routes
      if (url.startsWith(apiBaseUrl)) {
        const urlPath = new URL(url).pathname;
        const matched = allowedApiRegexes.some((regex) => regex.test(urlPath));
        expect(
          matched,
          `Request to backend path ${urlPath} must match allowed routes`,
        ).toBe(true);
      }
    }
  });
});
