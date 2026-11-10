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

  test("(M1) [MOCKED]: two folds with deliberately different loss values remain separate and match their payloads", async ({
    page,
  }) => {
    const testJobId = "00000000-0000-0000-0000-000000000091";
    const testExpId = "00000000-0000-0000-0000-000000000092";
    const mlpCandId = "c-mlp-two-folds";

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
                candidate_id: mlpCandId,
                family: "mlp",
                mean: 0.25,
                std: 0.01,
                mean_fit_seconds: 1.5,
                baseline_delta: -0.15,
                tied: false,
              },
            ],
            unranked: [],
          },
        });
      },
    );

    await page.route(`**/api/v1/candidates/${mlpCandId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          candidate_id: mlpCandId,
          task: "regression",
          family: "mlp",
          model_seed: 42,
          split_sha256: "split-sha-12345",
          primary_metric: "rmse",
          direction: "minimize",
          expected_fold_indices: [0, 1],
          folds: [
            {
              fold_index: 0,
              validation_row_ids: [1, 2],
              status: "completed",
              fit_seconds: 1.2,
              score_seconds: 0.1,
              epochs_trained: 3,
              best_epoch: 2,
              stop_reason: "early_stopping",
              loss_curve: [
                { epoch: 1, train_loss: 0.654321, val_loss: 0.543210 },
                { epoch: 2, train_loss: 0.432109, val_loss: 0.321098 },
                { epoch: 3, train_loss: 0.210987, val_loss: 0.198765 },
              ],
            },
            {
              fold_index: 1,
              validation_row_ids: [3, 4],
              status: "completed",
              fit_seconds: 1.1,
              score_seconds: 0.1,
              epochs_trained: 2,
              best_epoch: 1,
              stop_reason: "early_stopping",
              loss_curve: [
                { epoch: 1, train_loss: 0.987654, val_loss: 0.876543 },
                { epoch: 2, train_loss: 0.765432, val_loss: 0.654321 },
              ],
            },
          ],
          summary: [
            {
              name: "rmse",
              mean: 0.25,
              std: 0.01,
              valid_folds: 2,
              reason: null,
            },
          ],
          total_seconds: 2.3,
          run_config: null,
          diagnostics: {
            partition: "out_of_fold_training",
            sample_count: 4,
            points: [
              { row_id: 1, fold_index: 0, truth: 10.0, prediction: 9.8, residual: 0.2 },
              { row_id: 2, fold_index: 0, truth: 12.0, prediction: 12.1, residual: -0.1 },
              { row_id: 3, fold_index: 1, truth: 14.0, prediction: 13.9, residual: 0.1 },
              { row_id: 4, fold_index: 1, truth: 16.0, prediction: 16.2, residual: -0.2 },
            ],
            metrics: {
              task: "regression",
              sample_count: 4,
              metrics: [{ name: "rmse", value: 0.25, reason: null }],
            },
            roc_curve: [],
            pr_curve: [],
          },
          eligible: true,
        },
      });
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(page.locator("#ranked-candidates-table")).toBeVisible();

    // Click inspect button for MLP
    await page.locator("#inspect-btn-mlp").click();
    await expect(page.locator("#candidate-inspection-card")).toBeVisible();
    await expect(page.locator("#inspection-candidate-family")).toHaveText("mlp");
    await expect(page.locator("#inspection-candidate-id")).toHaveText(mlpCandId);

    // Verify educational val_loss note is visible
    await expect(page.locator("#val-loss-explanation")).toBeVisible();
    await expect(page.locator("#val-loss-explanation")).toContainText(
      "val_loss is the fold-local INNER early-stopping validation loss, not outer-CV validation performance and not holdout performance",
    );

    // Verify Fold 0 is selected by default
    await expect(page.locator("#active-fold-index")).toHaveText("0");
    const fold0Table = page.locator("#loss-curve-table-fold-0");
    await expect(fold0Table).toBeVisible();

    // Verify Fold 0 values match payload
    await expect(
      fold0Table.locator("tr[data-epoch='1'] .train-loss-cell"),
    ).toHaveText("0.654321");
    await expect(
      fold0Table.locator("tr[data-epoch='1'] .val-loss-cell"),
    ).toHaveText("0.543210");
    await expect(
      fold0Table.locator("tr[data-epoch='2'] .train-loss-cell"),
    ).toHaveText("0.432109");
    await expect(
      fold0Table.locator("tr[data-epoch='2'] .val-loss-cell"),
    ).toHaveText("0.321098");
    await expect(
      fold0Table.locator("tr[data-epoch='3'] .train-loss-cell"),
    ).toHaveText("0.210987");
    await expect(
      fold0Table.locator("tr[data-epoch='3'] .val-loss-cell"),
    ).toHaveText("0.198765");

    // Click Fold 1 tab
    await page.locator("#loss-fold-tab-1").click();
    await expect(page.locator("#active-fold-index")).toHaveText("1");
    const fold1Table = page.locator("#loss-curve-table-fold-1");
    await expect(fold1Table).toBeVisible();

    // Verify Fold 1 values match payload and are separate from Fold 0
    await expect(
      fold1Table.locator("tr[data-epoch='1'] .train-loss-cell"),
    ).toHaveText("0.987654");
    await expect(
      fold1Table.locator("tr[data-epoch='1'] .val-loss-cell"),
    ).toHaveText("0.876543");
    await expect(
      fold1Table.locator("tr[data-epoch='2'] .train-loss-cell"),
    ).toHaveText("0.765432");
    await expect(
      fold1Table.locator("tr[data-epoch='2'] .val-loss-cell"),
    ).toHaveText("0.654321");
    await expect(fold1Table.locator("tr[data-epoch='3']")).toHaveCount(0);
  });

  test("(M2) [MOCKED]: classification matrix orientation, ROC/PR tuple axes, and AP label/value match the payload", async ({
    page,
  }) => {
    const testJobId = "00000000-0000-0000-0000-000000000093";
    const testExpId = "00000000-0000-0000-0000-000000000094";
    const lrCandId = "c-lr-diagnostics";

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
            primary_metric: "f1",
            direction: "maximize",
            partition: "cross_validation_training",
            ranked: [
              {
                candidate_id: lrCandId,
                family: "logistic_regression",
                mean: 0.85,
                std: 0.02,
                mean_fit_seconds: 0.05,
                baseline_delta: 0.25,
                tied: false,
              },
            ],
            unranked: [],
          },
        });
      },
    );

    await page.route(`**/api/v1/candidates/${lrCandId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          candidate_id: lrCandId,
          task: "binary_classification",
          family: "logistic_regression",
          model_seed: 42,
          split_sha256: "split-sha-12345",
          primary_metric: "f1",
          direction: "maximize",
          expected_fold_indices: [0],
          folds: [
            {
              fold_index: 0,
              validation_row_ids: [1, 2],
              status: "completed",
              fit_seconds: 0.05,
              score_seconds: 0.01,
              epochs_trained: null,
              best_epoch: null,
              stop_reason: null,
              loss_curve: null,
            },
          ],
          summary: [
            {
              name: "f1",
              mean: 0.85,
              std: 0.02,
              valid_folds: 1,
              reason: null,
            },
          ],
          total_seconds: 0.06,
          run_config: null,
          diagnostics: {
            partition: "out_of_fold_training",
            sample_count: 100,
            points: [],
            metrics: {
              task: "binary_classification",
              sample_count: 100,
              metrics: [
                { name: "f1", value: 0.85, reason: null },
                { name: "average_precision", value: 0.9123, reason: null },
              ],
              confusion_matrix: [
                [45, 5],
                [10, 40],
              ],
            },
            roc_curve: [
              [0.0, 0.0],
              [0.1111, 0.8],
              [0.2222, 0.9],
              [1.0, 1.0],
            ],
            pr_curve: [
              [1.0, 0.5],
              [0.85, 0.92],
              [0.7, 0.95],
              [0.0, 1.0],
            ],
          },
          eligible: true,
        },
      });
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await page.locator("#inspect-btn-logistic_regression").click();
    await expect(page.locator("#candidate-inspection-card")).toBeVisible();

    // Verify partition label is out_of_fold_training
    await expect(page.locator("#diagnostics-partition")).toHaveText(
      "out_of_fold_training",
    );

    // Verify classical model loss curve not-applicable state
    await expect(page.locator("#loss-curve-not-applicable")).toBeVisible();
    await expect(page.locator("#loss-curve-not-applicable")).toContainText(
      "Classical models do not produce epoch loss curves",
    );

    // Verify confusion matrix orientation: Actual rows (0, 1) x Predicted columns (0, 1)
    await expect(page.locator("#confusion-matrix-table")).toBeVisible();
    await expect(page.locator("#cm-actual-0-pred-0")).toHaveText("45");
    await expect(page.locator("#cm-actual-0-pred-1")).toHaveText("5");
    await expect(page.locator("#cm-actual-1-pred-0")).toHaveText("10");
    await expect(page.locator("#cm-actual-1-pred-1")).toHaveText("40");

    // Verify Average precision (AP) display label and value
    await expect(page.locator("#average-precision-ap")).toBeVisible();
    await expect(page.locator("#average-precision-ap")).toContainText(
      "Average precision (AP):",
    );
    await expect(page.locator("#ap-value")).toHaveText("0.9123");

    // Verify ROC table headers and values: FPR, TPR
    const rocTable = page.locator("#roc-curve-table");
    await expect(rocTable).toBeVisible();
    await expect(rocTable.locator("th").nth(0)).toContainText(
      "False Positive Rate (FPR)",
    );
    await expect(rocTable.locator("th").nth(1)).toContainText(
      "True Positive Rate (TPR)",
    );
    await expect(rocTable.locator(".fpr-cell").nth(1)).toHaveText("0.1111");
    await expect(rocTable.locator(".tpr-cell").nth(1)).toHaveText("0.8000");

    // Verify PR table headers and values: Recall, Precision
    const prTable = page.locator("#pr-curve-table");
    await expect(prTable).toBeVisible();
    await expect(prTable.locator("th").nth(0)).toContainText("Recall");
    await expect(prTable.locator("th").nth(1)).toContainText("Precision");
    await expect(prTable.locator(".recall-cell").nth(1)).toHaveText("0.8500");
    await expect(prTable.locator(".precision-cell").nth(1)).toHaveText("0.9200");
  });

  test("(M3) [MOCKED]: missing/empty diagnostics, null reasons and failed-fold states show honest text without fabricated zeros or curves", async ({
    page,
  }) => {
    const testJobId = "00000000-0000-0000-0000-000000000095";
    const testExpId = "00000000-0000-0000-0000-000000000096";
    const failedCandId = "c-failed-mlp";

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
            ranked: [],
            unranked: [
              {
                candidate_id: failedCandId,
                family: "mlp",
                mean: null,
                std: null,
                mean_fit_seconds: null,
                baseline_delta: null,
                tied: false,
                reason: "fold_execution_failed",
              },
            ],
          },
        });
      },
    );

    await page.route(`**/api/v1/candidates/${failedCandId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          candidate_id: failedCandId,
          task: "regression",
          family: "mlp",
          model_seed: 42,
          split_sha256: "split-sha-12345",
          primary_metric: "rmse",
          direction: "minimize",
          expected_fold_indices: [0, 1],
          folds: [
            {
              fold_index: 0,
              validation_row_ids: [1, 2],
              status: "failed",
              fit_seconds: 0.1,
              score_seconds: 0.0,
              error: "CUDA out of memory",
              best_epoch: null,
              epochs_trained: null,
              stop_reason: null,
              loss_curve: null,
            },
            {
              fold_index: 1,
              validation_row_ids: [3, 4],
              status: "failed",
              fit_seconds: 0.0,
              score_seconds: 0.0,
              error: null,
              best_epoch: null,
              epochs_trained: null,
              stop_reason: "user_cancelled",
              loss_curve: [],
            },
          ],
          summary: [
            {
              name: "rmse",
              mean: null,
              std: null,
              valid_folds: 0,
              reason: "fold_execution_failed",
            },
          ],
          total_seconds: 0.1,
          run_config: null,
          diagnostics: null,
          eligible: false,
        },
      });
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(page.locator("#unranked-candidates-table")).toBeVisible();

    // Inspect the failed candidate from unranked table
    await page.locator("#unranked-candidates-table #inspect-btn-mlp").click();
    await expect(page.locator("#candidate-inspection-card")).toBeVisible();

    // Verify ineligible badge is shown
    await expect(page.locator("#inspection-ineligible-badge")).toBeVisible();
    await expect(page.locator("#inspection-ineligible-badge")).toHaveText(
      "Ineligible / Failed",
    );

    // Verify diagnostics unavailable shows honest backend reason
    await expect(page.locator("#diagnostics-unavailable")).toBeVisible();
    await expect(page.locator("#diagnostics-unavailable")).toContainText(
      "Diagnostics unavailable: fold_execution_failed",
    );

    // Verify no fabricated charts exist
    await expect(page.locator("#confusion-matrix-table")).not.toBeVisible();
    await expect(page.locator("#roc-curve-table")).not.toBeVisible();
    await expect(page.locator("#pr-curve-table")).not.toBeVisible();
    await expect(page.locator("#pred-vs-actual-table")).not.toBeVisible();
    await expect(page.locator("#residual-vs-pred-table")).not.toBeVisible();

    // Verify Fold 0 state
    await expect(page.locator("#active-fold-index")).toHaveText("0");
    await expect(page.locator("#active-fold-status")).toHaveText("failed");
    await expect(page.locator("#active-fold-error")).toHaveText(
      "Fold Error: CUDA out of memory",
    );
    await expect(page.locator("#loss-curve-empty")).toBeVisible();
    await expect(page.locator("#loss-curve-empty")).toHaveText(
      "Loss curve unavailable for Fold 0: CUDA out of memory",
    );
    await expect(page.locator("#loss-curve-table-fold-0")).not.toBeVisible();

    // Verify Fold 1 state
    await page.locator("#loss-fold-tab-1").click();
    await expect(page.locator("#active-fold-index")).toHaveText("1");
    await expect(page.locator("#active-fold-status")).toHaveText("failed");
    await expect(page.locator("#active-fold-stop-reason")).toHaveText(
      "user_cancelled",
    );
    await expect(page.locator("#loss-curve-empty")).toBeVisible();
    await expect(page.locator("#loss-curve-empty")).toHaveText(
      "Loss curve unavailable for Fold 1: user_cancelled",
    );
    await expect(page.locator("#loss-curve-table-fold-1")).not.toBeVisible();
  });

  test("(M4) [MOCKED]: keyboard selection/table access works; a delayed previous candidate response cannot overwrite the current selection", async ({
    page,
  }) => {
    const testJobId = "00000000-0000-0000-0000-000000000097";
    const testExpId = "00000000-0000-0000-0000-000000000098";
    const slowCandId = "c-slow-cand";
    const fastCandId = "c-fast-cand";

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
                candidate_id: slowCandId,
                family: "ridge",
                mean: 0.4,
                std: 0.02,
                mean_fit_seconds: 0.05,
                baseline_delta: -0.1,
                tied: false,
              },
              {
                candidate_id: fastCandId,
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

    let slowResolve: (() => void) | null = null;
    const slowPromise = new Promise<void>((resolve) => {
      slowResolve = resolve;
    });

    await page.route(`**/api/v1/candidates/*`, async (route) => {
      const url = route.request().url();
      if (url.includes(slowCandId)) {
        await new Promise((r) => setTimeout(r, 1000));
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            candidate_id: slowCandId,
            task: "regression",
            family: "ridge",
            model_seed: 42,
            split_sha256: "split-sha-12345",
            primary_metric: "rmse",
            direction: "minimize",
            expected_fold_indices: [0],
            folds: [],
            summary: [],
            total_seconds: 0.05,
            run_config: null,
            diagnostics: {
              partition: "out_of_fold_training",
              sample_count: 2,
              points: [
                {
                  row_id: 1,
                  fold_index: 0,
                  truth: 1.0,
                  prediction: 1.1,
                  residual: -0.1,
                },
              ],
              metrics: {
                task: "regression",
                sample_count: 2,
                metrics: [],
              },
              roc_curve: [],
              pr_curve: [],
            },
            eligible: true,
          },
        });
        slowResolve?.();
      } else if (url.includes(fastCandId)) {
        await new Promise((r) => setTimeout(r, 50));
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            candidate_id: fastCandId,
            task: "regression",
            family: "dummy",
            model_seed: 42,
            split_sha256: "split-sha-12345",
            primary_metric: "rmse",
            direction: "minimize",
            expected_fold_indices: [0],
            folds: [],
            summary: [],
            total_seconds: 0.01,
            run_config: null,
            diagnostics: {
              partition: "out_of_fold_training",
              sample_count: 2,
              points: [
                {
                  row_id: 1,
                  fold_index: 0,
                  truth: 1.0,
                  prediction: 0.5,
                  residual: 0.5,
                },
              ],
              metrics: {
                task: "regression",
                sample_count: 2,
                metrics: [],
              },
              roc_curve: [],
              pr_curve: [],
            },
            eligible: true,
          },
        });
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(page.locator("#inspection-empty")).toBeVisible();

    // Keyboard selection test: Tab to inspect ridge button and trigger with Enter
    await page.locator("#inspect-btn-ridge").focus();
    await page.keyboard.press("Enter");

    // Immediately click inspect dummy button (fast candidate) before slow ridge resolves
    await page.locator("#inspect-btn-dummy").click();

    // Fast candidate (dummy) should appear
    await expect(page.locator("#inspection-candidate-id")).toHaveText(
      fastCandId,
      {
        timeout: 5000,
      },
    );
    await expect(page.locator("#inspection-candidate-family")).toHaveText("dummy");

    // Wait for the slow ridge request to complete
    await slowPromise;
    // Wait brief interval to confirm no stale overwrite
    await page.waitForTimeout(300);

    // Verify inspection STILL shows fastCandId (dummy), NOT overwritten by stale ridge response
    await expect(page.locator("#inspection-candidate-id")).toHaveText(fastCandId);
    await expect(page.locator("#inspection-candidate-family")).toHaveText("dummy");

    // Verify accessible table for predicted vs actual is accessible in the DOM
    const predTable = page.locator("#pred-vs-actual-table");
    await expect(predTable).toBeVisible();
    await expect(predTable.locator(".actual-cell").first()).toHaveText("1.0000");
    await expect(predTable.locator(".pred-cell").first()).toHaveText("0.5000");
  });

  test("(F1-inspection) [MOCKED] genuine token change invalidates pending candidate inspection request and old response cannot overwrite replacement state", async ({
    page,
  }) => {
    const testJobId = "00000000-0000-0000-0000-000000000101";
    const testExpId = "00000000-0000-0000-0000-000000000102";
    const initialToken = sessionToken;
    const replacementToken = "replacement-token-f1-test";
    const initialCandId = "c-initial-mlp";
    const replacementCandId = "c-replacement-ridge";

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
        const reqToken = route.request().headers()["x-modelarena-token"];
        if (reqToken === initialToken) {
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
                  candidate_id: initialCandId,
                  family: "mlp",
                  mean: 0.25,
                  std: 0.01,
                  mean_fit_seconds: 1.5,
                  baseline_delta: -0.15,
                  tied: false,
                },
              ],
              unranked: [],
            },
          });
        } else if (reqToken === replacementToken) {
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
                  candidate_id: replacementCandId,
                  family: "ridge",
                  mean: 0.35,
                  std: 0.02,
                  mean_fit_seconds: 0.1,
                  baseline_delta: -0.05,
                  tied: false,
                },
              ],
              unranked: [],
            },
          });
        } else {
          await route.fulfill({ status: 401, json: { message: "unauthorized" } });
        }
      },
    );

    let resolveOldInspection: (() => void) | null = null;
    const oldInspectionPromise = new Promise<void>((resolve) => {
      resolveOldInspection = resolve;
    });

    await page.route(`**/api/v1/candidates/*`, async (route) => {
      const url = route.request().url();
      if (url.includes(initialCandId)) {
        await oldInspectionPromise;
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            candidate_id: initialCandId,
            task: "regression",
            family: "mlp",
            model_seed: 42,
            split_sha256: "split-sha-12345",
            primary_metric: "rmse",
            direction: "minimize",
            expected_fold_indices: [0],
            folds: [
              {
                fold_index: 0,
                validation_row_ids: [1, 2],
                status: "completed",
                fit_seconds: 1.2,
                score_seconds: 0.1,
                epochs_trained: 3,
                best_epoch: 2,
                stop_reason: "early_stopping",
                loss_curve: [
                  { epoch: 1, train_loss: 0.5, val_loss: 0.4 },
                ],
              },
            ],
            summary: [],
            total_seconds: 1.3,
            run_config: null,
            diagnostics: {
              partition: "out_of_fold_training",
              sample_count: 2,
              points: [
                { row_id: 1, fold_index: 0, truth: 10.0, prediction: 9.8, residual: 0.2 },
              ],
              metrics: { task: "regression", sample_count: 2, metrics: [] },
              roc_curve: [],
              pr_curve: [],
            },
            eligible: true,
          },
        });
      } else if (url.includes(replacementCandId)) {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            candidate_id: replacementCandId,
            task: "regression",
            family: "ridge",
            model_seed: 42,
            split_sha256: "split-sha-12345",
            primary_metric: "rmse",
            direction: "minimize",
            expected_fold_indices: [0],
            folds: [],
            summary: [],
            total_seconds: 0.1,
            run_config: null,
            diagnostics: {
              partition: "out_of_fold_training",
              sample_count: 2,
              points: [
                { row_id: 1, fold_index: 0, truth: 10.0, prediction: 10.1, residual: -0.1 },
              ],
              metrics: { task: "regression", sample_count: 2, metrics: [] },
              roc_curve: [],
              pr_curve: [],
            },
            eligible: true,
          },
        });
      }
    });

    // Step 1: Load initial leaderboard and select candidate
    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(initialToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(
      page.locator("#ranked-candidates-table [data-family='mlp']"),
    ).toBeVisible();

    // Click Inspect to start initial candidate inspection (held pending)
    await page.locator("#inspect-btn-mlp").click();
    await expect(page.locator("#inspection-loading")).toBeVisible();

    // Step 2: Change #token-input to a genuinely different token
    await page.locator("#token-input").fill(replacementToken);

    // Step 3: Allow replacement leaderboard to finish
    await expect(
      page.locator("#ranked-candidates-table [data-family='ridge']"),
    ).toBeVisible();
    await expect(
      page.locator("#ranked-candidates-table [data-family='mlp']"),
    ).not.toBeVisible();

    // Step 4: Release OLD inspection response BEFORE clicking any new Inspect button
    resolveOldInspection?.();
    await page.waitForTimeout(300);

    // Step 5: Assert old candidate is absent, no stale loading/error, empty inspection state shown
    await expect(page.locator("#inspection-candidate-id")).not.toBeVisible();
    await expect(page.locator("#inspection-loading")).not.toBeVisible();
    await expect(page.locator("#inspection-error")).not.toBeVisible();
    await expect(page.locator("#inspection-empty")).toBeVisible();

    // Step 6: Inspect candidate from replacement leaderboard and verify returned ID and values
    await page.locator("#inspect-btn-ridge").click();
    await expect(page.locator("#candidate-inspection-card")).toBeVisible();
    await expect(page.locator("#inspection-candidate-id")).toHaveText(replacementCandId);
    await expect(page.locator("#inspection-candidate-family")).toHaveText("ridge");
  });

  test("(F1-inspection-whitespace) [MOCKED] whitespace-only token edit during pending inspection preserves request and allows completion", async ({
    page,
  }) => {
    const testJobId = "00000000-0000-0000-0000-000000000103";
    const testExpId = "00000000-0000-0000-0000-000000000104";
    const testCandId = "c-ws-mlp";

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
                candidate_id: testCandId,
                family: "mlp",
                mean: 0.25,
                std: 0.01,
                mean_fit_seconds: 1.5,
                baseline_delta: -0.15,
                tied: false,
              },
            ],
            unranked: [],
          },
        });
      },
    );

    let resolveInspection: (() => void) | null = null;
    const inspectionPromise = new Promise<void>((resolve) => {
      resolveInspection = resolve;
    });

    await page.route(`**/api/v1/candidates/${testCandId}`, async (route) => {
      await inspectionPromise;
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          candidate_id: testCandId,
          task: "regression",
          family: "mlp",
          model_seed: 42,
          split_sha256: "split-sha-12345",
          primary_metric: "rmse",
          direction: "minimize",
          expected_fold_indices: [0],
          folds: [
            {
              fold_index: 0,
              validation_row_ids: [1, 2],
              status: "completed",
              fit_seconds: 1.2,
              score_seconds: 0.1,
              epochs_trained: 3,
              best_epoch: 2,
              stop_reason: "early_stopping",
              loss_curve: [
                { epoch: 1, train_loss: 0.5, val_loss: 0.4 },
              ],
            },
          ],
          summary: [],
          total_seconds: 1.3,
          run_config: null,
          diagnostics: {
            partition: "out_of_fold_training",
            sample_count: 2,
            points: [],
            metrics: { task: "regression", sample_count: 2, metrics: [] },
            roc_curve: [],
            pr_curve: [],
          },
          eligible: true,
        },
      });
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await page.locator("#inspect-btn-mlp").click();
    await expect(page.locator("#inspection-loading")).toBeVisible();

    // Whitespace-only edit: append trailing space to #token-input
    await page.locator("#token-input").fill(`${sessionToken} `);

    // Release inspection response
    resolveInspection?.();

    // Verify candidate inspection finishes successfully (neither reset nor stranded in loading)
    await expect(page.locator("#candidate-inspection-card")).toBeVisible();
    await expect(page.locator("#inspection-candidate-id")).toHaveText(testCandId);
    await expect(page.locator("#inspection-candidate-family")).toHaveText("mlp");
    await expect(page.locator("#inspection-loading")).not.toBeVisible();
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

      // Permit only the Vite source module; finalization API requests remain forbidden.
      expect(url.toLowerCase()).not.toContain("holdout");
      if (!(req.method === "GET" &&
        new URL(url).origin === "http://127.0.0.1:5173" &&
        new URL(url).pathname === "/src/features/finalization/FinalEvaluation.tsx")) {
        expect(url.toLowerCase()).not.toContain("finalization");
      }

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

  test("(R1) REAL: inspect completed MLP and classical regression candidate; compare displayed/table loss and diagnostic values with direct GET candidate responses; verify no holdout or finalization requests", async ({
    page,
  }) => {
    test.setTimeout(60000);

    const r1Requests: Array<{ url: string; method: string }> = [];
    page.on("request", (req) => {
      r1Requests.push({ url: req.url(), method: req.method() });
    });

    // Fetch the ground-truth leaderboard directly from backend API
    const res = await fetch(
      `${apiBaseUrl}/api/v1/experiments/${sharedExperimentId}/leaderboard`,
      {
        headers: { "X-ModelArena-Token": sessionToken },
      },
    );
    expect(res.status).toBe(200);
    const lb = await res.json();
    expect(lb.ranked.length).toBeGreaterThan(0);

    // Find MLP and a completed classical candidate (e.g. ridge, dummy, random_forest)
    const mlpEntry = lb.ranked.find((e: any) => e.family === "mlp");
    const classicalEntry = lb.ranked.find((e: any) => e.family !== "mlp");
    expect(mlpEntry).toBeDefined();
    expect(classicalEntry).toBeDefined();

    // Fetch direct GET candidate responses for ground truth verification
    const mlpRes = await fetch(
      `${apiBaseUrl}/api/v1/candidates/${mlpEntry.candidate_id}`,
      {
        headers: { "X-ModelArena-Token": sessionToken },
      },
    );
    expect(mlpRes.status).toBe(200);
    const mlpDetails = await mlpRes.json();

    const classicalRes = await fetch(
      `${apiBaseUrl}/api/v1/candidates/${classicalEntry.candidate_id}`,
      {
        headers: { "X-ModelArena-Token": sessionToken },
      },
    );
    expect(classicalRes.status).toBe(200);
    const classicalDetails = await classicalRes.json();

    // Navigate to comparison page
    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${sharedJobId}&experimentId=${sharedExperimentId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(page.locator("#ranked-candidates-table")).toBeVisible();

    // Inspect MLP candidate
    await page.locator(`#inspect-btn-${mlpEntry.family}`).click();
    await expect(page.locator("#candidate-inspection-card")).toBeVisible();
    await expect(page.locator("#inspection-candidate-id")).toHaveText(
      mlpDetails.candidate_id,
    );
    await expect(page.locator("#inspection-candidate-family")).toHaveText("mlp");
    await expect(page.locator("#inspection-candidate-seed")).toHaveText(
      String(mlpDetails.model_seed),
    );
    await expect(page.locator("#diagnostics-partition")).toHaveText(
      "out_of_fold_training",
    );

    // Assert known completed MLP fixture has required first fold and nonempty loss_curve (F2)
    expect(mlpDetails.folds).toBeDefined();
    expect(mlpDetails.folds.length).toBeGreaterThan(0);
    const fold0 = mlpDetails.folds[0];
    expect(fold0).toBeDefined();
    expect(fold0.loss_curve).toBeDefined();
    expect(Array.isArray(fold0.loss_curve)).toBe(true);
    expect(fold0.loss_curve.length).toBeGreaterThan(0);

    // Verify Fold 0 MLP loss curve table against direct GET response (unconditional)
    await expect(page.locator("#active-fold-index")).toHaveText("0");
    const fold0Table = page.locator("#loss-curve-table-fold-0");
    await expect(fold0Table).toBeVisible();

    // Check first epoch and last epoch in table
    const firstEpoch = fold0.loss_curve[0];
    const lastEpoch = fold0.loss_curve[fold0.loss_curve.length - 1];

    await expect(
      fold0Table.locator(
        `tr[data-epoch='${firstEpoch.epoch}'] .train-loss-cell`,
      ),
    ).toHaveText(firstEpoch.train_loss.toFixed(6));
    await expect(
      fold0Table.locator(
        `tr[data-epoch='${firstEpoch.epoch}'] .val-loss-cell`,
      ),
    ).toHaveText(firstEpoch.val_loss.toFixed(6));

    await expect(
      fold0Table.locator(
        `tr[data-epoch='${lastEpoch.epoch}'] .train-loss-cell`,
      ),
    ).toHaveText(lastEpoch.train_loss.toFixed(6));
    await expect(
      fold0Table.locator(
        `tr[data-epoch='${lastEpoch.epoch}'] .val-loss-cell`,
      ),
    ).toHaveText(lastEpoch.val_loss.toFixed(6));

    // Assert MLP candidate has non-null diagnostics with nonempty points (F2)
    expect(mlpDetails.diagnostics).toBeDefined();
    expect(mlpDetails.diagnostics).not.toBeNull();
    expect(Array.isArray(mlpDetails.diagnostics.points)).toBe(true);
    expect(mlpDetails.diagnostics.points.length).toBeGreaterThan(0);

    // Verify regression diagnostic points table for MLP against direct GET response (unconditional)
    const predTable = page.locator("#pred-vs-actual-table");
    await expect(predTable).toBeVisible();

    const firstPoint = mlpDetails.diagnostics.points[0];
    const row = predTable.locator(`tr[data-row-id='${firstPoint.row_id}']`);
    await expect(row.locator(".actual-cell")).toHaveText(
      firstPoint.truth.toFixed(4),
    );
    await expect(row.locator(".pred-cell")).toHaveText(
      firstPoint.prediction.toFixed(4),
    );

    const resTable = page.locator("#residual-vs-pred-table");
    await expect(resTable).toBeVisible();
    const resRow = resTable.locator(`tr[data-row-id='${firstPoint.row_id}']`);
    await expect(resRow.locator(".pred-cell")).toHaveText(
      firstPoint.prediction.toFixed(4),
    );
    await expect(resRow.locator(".residual-cell")).toHaveText(
      firstPoint.residual.toFixed(4),
    );

    // Now inspect Classical candidate
    await page.locator(`#inspect-btn-${classicalEntry.family}`).click();
    await expect(page.locator("#inspection-candidate-id")).toHaveText(
      classicalDetails.candidate_id,
    );
    await expect(page.locator("#inspection-candidate-family")).toHaveText(
      classicalEntry.family,
    );

    // Verify classical candidate has honest not-applicable state for loss curves
    await expect(page.locator("#loss-curve-not-applicable")).toBeVisible();
    await expect(page.locator("#loss-curve-not-applicable")).toContainText(
      "Classical models do not produce epoch loss curves",
    );

    // Assert classical candidate has non-null diagnostics with nonempty points (F2)
    expect(classicalDetails.diagnostics).toBeDefined();
    expect(classicalDetails.diagnostics).not.toBeNull();
    expect(Array.isArray(classicalDetails.diagnostics.points)).toBe(true);
    expect(classicalDetails.diagnostics.points.length).toBeGreaterThan(0);

    // Verify regression diagnostics points for classical candidate (unconditional)
    const classicalPredTable = page.locator("#pred-vs-actual-table");
    await expect(classicalPredTable).toBeVisible();

    const firstClassicalPoint = classicalDetails.diagnostics.points[0];
    const classicalRow = classicalPredTable.locator(
      `tr[data-row-id='${firstClassicalPoint.row_id}']`,
    );
    await expect(classicalRow.locator(".actual-cell")).toHaveText(
      firstClassicalPoint.truth.toFixed(4),
    );
    await expect(classicalRow.locator(".pred-cell")).toHaveText(
      firstClassicalPoint.prediction.toFixed(4),
    );

    // Audit requests for this test
    const allRequests = [...recordedRequests, ...r1Requests];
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
      expect(url.toLowerCase()).not.toContain("holdout");
      if (!(req.method === "GET" &&
        new URL(url).origin === "http://127.0.0.1:5173" &&
        new URL(url).pathname === "/src/features/finalization/FinalEvaluation.tsx")) {
        expect(url.toLowerCase()).not.toContain("finalization");
      }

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
