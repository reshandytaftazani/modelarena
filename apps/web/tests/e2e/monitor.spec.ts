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
    path.join(os.tmpdir(), "modelarena-e2e-monitor-temp-"),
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
  }

  if (tempModelArenaHome && fs.existsSync(tempModelArenaHome)) {
    try {
      fs.rmSync(tempModelArenaHome, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error
    }
  }
});

async function setupRegressionDataset(page: any, fileName: string) {
  const csvContent = generate100RowRegressionCsv();
  const filePath = path.join(tempModelArenaHome, fileName);
  fs.writeFileSync(filePath, csvContent);

  await page.goto(
    `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}`,
  );

  await page.locator("#check-health-button").click();
  await expect(page.locator("text=Storage Status:")).toBeVisible();

  await page.locator("#dataset-file-input").setInputFiles(filePath);
  await page.locator("#upload-button").click();
  await expect(page.locator("#structural-preview-card")).toBeVisible();

  await page.locator("#target-select").selectOption("target");
  await page.locator("#task-select").selectOption("regression");
  await page.locator("#submit-config-button").click();
  await expect(page.locator("#training-profile-card")).toBeVisible();
  await expect(page.locator("#experiment-config-card")).toBeVisible();
}

test.describe("D23b: Mocked Monitoring Tests", () => {
  test("(M1) [MOCKED] failed job shows safe_error as sent", async ({ page }) => {
    const testJobId = "00000000-0000-0000-0000-000000000001";
    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: "00000000-0000-0000-0000-000000000011",
          kind: "cv",
          state: "failed",
          cancel_requested: false,
          stage: "failed",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: "resource_pressure",
          progress: null,
        },
      });
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}`,
    );

    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(page.locator("#enqueued-job-state")).toHaveText("failed");
    await expect(page.locator("#job-safe-error")).toBeVisible();
    await expect(page.locator("#job-safe-error")).toContainText("safe_error: resource_pressure");

    // Verify retry button is shown for failed cv job
    await expect(page.locator("#retry-job-button")).toBeVisible();
    // Verify cancel button is not shown for terminal job
    await expect(page.locator("#cancel-job-button")).not.toBeVisible();
  });

  test("(M2) [MOCKED] interrupted job shows the retry action, retry posts one request with a stable key and reuses it after a forced failure", async ({ page }) => {
    const testJobId = "00000000-0000-0000-0000-000000000002";
    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: "00000000-0000-0000-0000-000000000022",
          kind: "cv",
          state: "interrupted",
          cancel_requested: false,
          stage: "interrupted",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: "owner_lost",
          progress: null,
        },
      });
    });

    const retryPayloads: string[] = [];
    let retryAttempt = 0;
    await page.route(`**/api/v1/jobs/${testJobId}/retry`, async (route) => {
      const body = JSON.parse(route.request().postData() || "{}");
      retryPayloads.push(body.idempotency_key);
      retryAttempt++;

      if (retryAttempt === 1) {
        // Forced failure on first attempt
        await route.fulfill({
          status: 500,
          contentType: "application/json",
          json: {
            error: {
              code: "simulated_error",
              message: "Simulated retry failure",
              details: [],
              request_id: "req-err-1",
            },
          },
        });
      } else {
        // Successful response on second attempt
        await route.fulfill({
          status: 202,
          contentType: "application/json",
          json: {
            job_id: "00000000-0000-0000-0000-000000000023",
            experiment_id: "00000000-0000-0000-0000-000000000022",
            kind: "cv",
            state: "queued",
            cancel_requested: false,
            stage: "starting",
            created_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
            heartbeat_at: null,
            safe_error: null,
            progress: null,
          },
        });
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}`,
    );

    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(page.locator("#enqueued-job-state")).toHaveText("interrupted");
    await expect(page.locator("#retry-job-button")).toBeVisible();

    // Click retry (attempt 1 -> fails)
    await page.locator("#retry-job-button").click();
    await expect(page.locator("#retry-error")).toBeVisible();
    await expect(page.locator("#retry-error")).toContainText(
      "(simulated_error): Simulated retry failure",
    );
    expect(retryPayloads.length).toBe(1);

    // Mock GET for the retried job
    await page.route("**/api/v1/jobs/00000000-0000-0000-0000-000000000023", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: "00000000-0000-0000-0000-000000000023",
          experiment_id: "00000000-0000-0000-0000-000000000022",
          kind: "cv",
          state: "queued",
          cancel_requested: false,
          stage: "starting",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    // Click retry again (attempt 2 -> succeeds, reuses identical idempotency_key)
    await page.locator("#retry-job-button").click();
    await expect(page.locator("#enqueued-job-id")).toHaveText(
      "00000000-0000-0000-0000-000000000023",
    );
    expect(retryPayloads.length).toBe(2);
    expect(retryPayloads[0]).toBe(retryPayloads[1]);
    expect(retryPayloads[0].length).toBeGreaterThan(0);
  });

  test("(M3) [MOCKED] network error -> reconnect state, manual reconnect resumes", async ({ page }) => {
    const testJobId = "00000000-0000-0000-0000-000000000003";
    let pollCount = 0;
    let failRequests = false;
    let jobCompleted = false;

    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      pollCount++;
      if (failRequests) {
        await route.abort("failed");
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: "00000000-0000-0000-0000-000000000033",
          kind: "cv",
          state: jobCompleted ? "completed" : "running",
          cancel_requested: false,
          stage: jobCompleted ? "completed" : "fitting",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}`,
    );

    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(page.locator("#enqueued-job-state")).toHaveText("running");

    // Trigger network failure on subsequent poll
    failRequests = true;
    await expect(page.locator("#reconnect-alert")).toBeVisible({ timeout: 5000 });
    await expect(page.locator("#reconnect-button")).toBeVisible();

    // Verify polling is stopped: no additional polls happen while disconnected
    const pollsSnapshot = pollCount;
    await page.waitForTimeout(2500);
    expect(pollCount).toBe(pollsSnapshot);

    // Restore network and mark completed
    failRequests = false;
    jobCompleted = true;
    await page.locator("#reconnect-button").click();

    // Reconnected successfully
    await expect(page.locator("#reconnect-alert")).not.toBeVisible();
    await expect(page.locator("#enqueued-job-state")).toHaveText("completed");
  });

  test("(M4) [MOCKED] no element contains ETA, remaining, or a percentage that is not in the server response", async ({ page }) => {
    const testJobId = "00000000-0000-0000-0000-000000000004";
    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: "00000000-0000-0000-0000-000000000044",
          kind: "cv",
          state: "running",
          cancel_requested: false,
          stage: "fitting",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: new Date().toISOString(),
          safe_error: null,
          progress: {
            family: "random_forest",
            fold_index: 2,
            finished_units: 8,
            total_units: 20,
          },
        },
      });
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}`,
    );

    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(page.locator("#job-progress-section")).toBeVisible();
    await expect(page.locator("#job-progress-family")).toHaveText("random_forest");
    await expect(page.locator("#job-progress-fold")).toHaveText("2");
    await expect(page.locator("#job-progress-units")).toContainText("8 / 20");

    const cardText = await page.locator("#enqueued-experiment-card").innerText();

    // Verify no ETA word
    expect(cardText).not.toMatch(/\bETA\b/);
    // Verify no "remaining" word
    expect(cardText.toLowerCase()).not.toContain("remaining");
    // Verify no percentage symbol %
    expect(cardText).not.toContain("%");
  });

  test("(M5) [MOCKED] queued with worker not_detected shows the honest note", async ({ page }) => {
    const testJobId = "00000000-0000-0000-0000-000000000005";
    await page.route("**/health", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          api_version: "v1",
          storage: "available",
          worker: "not_detected",
        },
      });
    });

    await page.route(`**/api/v1/jobs/${testJobId}`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: testJobId,
          experiment_id: "00000000-0000-0000-0000-000000000055",
          kind: "cv",
          state: "queued",
          cancel_requested: false,
          stage: "starting",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}`,
    );

    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(page.locator("#enqueued-job-state")).toHaveText("queued");
    await expect(page.locator("#job-worker-offline-note")).toBeVisible();
    await expect(page.locator("#job-worker-offline-note")).toContainText("Worker is offline (not_detected)");
    await expect(page.locator("#job-worker-offline-note")).toContainText("No ETA or artificial progress is fabricated");
  });

  test("(M6) [MOCKED] refresh metadata shows unavailable instead of invented seed or metric", async ({ page }) => {
    await setupRegressionDataset(page, "m6_data.csv");

    // Select primary metric "mae" and model seed "7"
    await page.locator("#primary-metric-select").selectOption("mae");
    await page.locator("#model-seed-input").fill("7");

    // Enqueue experiment
    await page.locator("#enqueue-experiment-button").click();
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();

    // Verify submitted values on fresh card
    await expect(page.locator("#enqueued-primary-metric")).toHaveText("mae");
    await expect(page.locator("#enqueued-model-seed")).toHaveText("7");
    await expect(page.locator("#enqueued-job-state")).toHaveText("queued");

    const jobId = (await page.locator("#enqueued-job-id").innerText()).trim();
    expect(jobId.length).toBeGreaterThan(0);

    // 1. Manual resume: Reload page (clearing in-memory token)
    await page.reload();
    await expect(page.locator("#resume-monitoring-card")).toBeVisible();
    await expect(page.locator("#resume-prompt-text")).toContainText(
      `Enter the session token to resume monitoring job ${jobId}`,
    );

    // Enter token and resume
    await page.locator("#resume-token-input").fill(sessionToken);
    await page.locator("#resume-monitoring-button").click();

    // Verify same job ID and state reconstructed
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(page.locator("#enqueued-job-id")).toHaveText(jobId);
    await expect(page.locator("#enqueued-job-state")).toHaveText("queued");

    // Assert missing configuration fields are explicitly unavailable, NEVER invented
    await expect(page.locator("#enqueued-primary-metric")).toHaveText("Unavailable after refresh");
    await expect(page.locator("#enqueued-model-seed")).toHaveText("Unavailable after refresh");
    await expect(page.locator("#enqueued-primary-metric")).not.toHaveText("(resumed)");
    await expect(page.locator("#enqueued-model-seed")).not.toHaveText("42");

    // 2. Automatic resume: Navigate with supplied token in URL parameter
    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${jobId}`,
    );

    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(page.locator("#enqueued-job-id")).toHaveText(jobId);
    await expect(page.locator("#enqueued-job-state")).toHaveText("queued");
    await expect(page.locator("#enqueued-primary-metric")).toHaveText("Unavailable after refresh");
    await expect(page.locator("#enqueued-model-seed")).toHaveText("Unavailable after refresh");
    await expect(page.locator("#enqueued-primary-metric")).not.toHaveText("(resumed)");
    await expect(page.locator("#enqueued-model-seed")).not.toHaveText("42");
  });

  test("(M7) [MOCKED] disconnect then new job clears previous disconnect state and resumes polling", async ({ page }) => {
    const jobAId = "00000000-0000-0000-0000-000000000071";
    const jobBId = "00000000-0000-0000-0000-000000000072";
    let pollCountA = 0;
    let failA = false;
    let pollCountB = 0;
    let stateB = "queued";

    // Mock GET for job A
    await page.route(`**/api/v1/jobs/${jobAId}`, async (route) => {
      pollCountA++;
      if (failA) {
        await route.abort("failed");
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: jobAId,
          experiment_id: "00000000-0000-0000-0000-000000000070",
          kind: "cv",
          state: "running",
          cancel_requested: false,
          stage: "fitting",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    // Mock GET for job B
    await page.route(`**/api/v1/jobs/${jobBId}`, async (route) => {
      pollCountB++;
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: jobBId,
          experiment_id: "00000000-0000-0000-0000-000000000080",
          kind: "cv",
          state: stateB,
          cancel_requested: false,
          stage: stateB === "completed" ? "completed" : "fitting",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    // 1. Load job A successfully before forcing later polling failure
    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${jobAId}`,
    );
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(page.locator("#enqueued-job-id")).toHaveText(jobAId);
    await expect(page.locator("#enqueued-job-state")).toHaveText("running");

    // 2. Force polling failure for A
    failA = true;
    await expect(page.locator("#reconnect-alert")).toBeVisible({ timeout: 5000 });
    await expect(page.locator("#reconnect-button")).toBeVisible();

    // Assert polling for A is stopped
    const snapA = pollCountA;
    await page.waitForTimeout(2500);
    expect(pollCountA).toBe(snapA);

    // 3. In the SAME mounted page (no navigation, no reload): upload/configure and enqueue B
    await page.route("**/api/v1/datasets", async (route) => {
      if (route.request().method() === "POST") {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            dataset_id: "00000000-0000-0000-0000-000000000081",
            raw_sha256: "b".repeat(64),
            canonical_sha256: "b".repeat(64),
            columns: ["x", "target"],
            row_count: 100,
            byte_count: 1000,
          },
        });
        return;
      }
      await route.continue();
    });

    await page.route("**/api/v1/datasets/**/configurations", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          configuration_id: "00000000-0000-0000-0000-000000000082",
          profile: {
            partition: "train",
            row_count: 80,
            feature_count: 1,
            features: [
              {
                name: "x",
                dtype: "numeric",
                missing_count: 0,
                unique_count: 80,
                std: 1.0,
                quartiles: [0, 25, 50, 75, 100],
                numeric: null,
                top_counts: [],
              },
            ],
            target: {
              task: "regression",
              class_counts: [],
              minority_ratio: null,
              numeric: null,
            },
            duplicates: {
              feature_groups: 0,
              feature_extra_rows: 0,
              full_row_groups: 0,
              full_row_extra_rows: 0,
              conflicting_label_groups: 0,
            },
            warnings: [],
            warnings_truncated: false,
          },
          holdout_lock: "reserved",
        },
      });
    });

    await page.route("**/api/v1/experiments", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          experiment_id: "00000000-0000-0000-0000-000000000080",
        },
      });
    });

    await page.route("**/api/v1/experiments/**/jobs", async (route) => {
      await route.fulfill({
        status: 202,
        contentType: "application/json",
        json: {
          job_id: jobBId,
          experiment_id: "00000000-0000-0000-0000-000000000080",
          kind: "cv",
          state: "queued",
          cancel_requested: false,
          stage: "starting",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    // Provide a file to input and upload
    const dummyPath = path.join(tempModelArenaHome, "m7_dummy.csv");
    fs.writeFileSync(dummyPath, "x,target\n1,2\n");
    await page.locator("#dataset-file-input").setInputFiles(dummyPath);
    await page.locator("#upload-button").click();
    await expect(page.locator("#structural-preview-card")).toBeVisible();

    await page.locator("#target-select").selectOption("target");
    await page.locator("#task-select").selectOption("regression");
    await page.locator("#submit-config-button").click();
    await expect(page.locator("#experiment-config-card")).toBeVisible();

    // Enqueue B
    await page.locator("#enqueue-experiment-button").click();
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(page.locator("#enqueued-job-id")).toHaveText(jobBId);

    // 4. Assert A's reconnect alert disappears
    await expect(page.locator("#reconnect-alert")).not.toBeVisible();

    // 5. Assert polling GET requests for B resume
    await expect.poll(() => pollCountB).toBeGreaterThan(0);

    // 6. UI follows B's queued -> running -> completed responses
    stateB = "running";
    await expect(page.locator("#enqueued-job-state")).toHaveText("running", { timeout: 5000 });

    stateB = "completed";
    await expect(page.locator("#enqueued-job-state")).toHaveText("completed", { timeout: 5000 });
  });
});

test.describe("D23b: Real Worker Monitoring", () => {
  test.beforeAll(async () => {
    test.setTimeout(60000);

    // Precondition: check available RAM >= 5.5 GiB
    const freeMemGiB = os.freemem() / (1024 * 1024 * 1024);
    console.log(`[Real Worker Suite] Free RAM before run: ${freeMemGiB.toFixed(2)} GiB`);
    if (freeMemGiB < 5.5) {
      throw new Error(
        `close other applications: the worker needs 4 GiB available RAM (current free: ${freeMemGiB.toFixed(2)} GiB)`,
      );
    }

    const repoRoot = path.resolve(__dirname, "../../../../");

    // Start REAL worker in the same MODELARENA_HOME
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
      throw new Error("Worker failed to register online presence within 30 seconds.");
    }
    console.log("REAL worker running and online in", tempModelArenaHome);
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
  });

  test("R1 (REAL worker): enqueue -> state moves queued -> running -> completed, progress fields shown only from the server", async ({ page }) => {
    test.setTimeout(180_000);
    const start = Date.now();

    await setupRegressionDataset(page, "real_worker_r1.csv");
    await page.locator("#enqueue-experiment-button").click();
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();

    // Verify initial queued state
    await expect(page.locator("#enqueued-job-state")).toHaveText("queued");

    // Worker picks up job -> running
    await expect(page.locator("#enqueued-job-state")).toHaveText("running", { timeout: 35000 });

    // Progress details appear as worker publishes them
    await expect(page.locator("#job-progress-section")).toBeVisible({ timeout: 60000 });
    await expect(page.locator("#job-progress-family")).toBeVisible();
    await expect(page.locator("#job-progress-fold")).toBeVisible();
    await expect(page.locator("#job-progress-units")).toBeVisible();

    // Verify units format is finished / total
    const unitsText = await page.locator("#job-progress-units").innerText();
    expect(unitsText).toMatch(/\d+\s*\/\s*\d+/);

    // Job finishes with completed state
    await expect(page.locator("#enqueued-job-state")).toHaveText("completed", { timeout: 120000 });

    const elapsedSeconds = ((Date.now() - start) / 1000).toFixed(1);
    console.log(`[R1 MEASURED RUNTIME] Complete job execution: ${elapsedSeconds} seconds`);
  });

  test("R2 (REAL worker): refresh mid-job reconstructs the view after the token is re-entered", async ({ page }) => {
    test.setTimeout(180_000);
    const start = Date.now();

    await setupRegressionDataset(page, "real_worker_r2.csv");
    await page.locator("#enqueue-experiment-button").click();
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();

    const jobId = (await page.locator("#enqueued-job-id").innerText()).trim();
    expect(jobId.length).toBeGreaterThan(0);

    // Wait until job is claimed and running
    await expect(page.locator("#enqueued-job-state")).toHaveText("running", { timeout: 35000 });

    // Refresh page mid-job
    await page.reload();

    // Verify token is NOT persisted and user is prompted to enter session token
    await expect(page.locator("#resume-monitoring-card")).toBeVisible();
    await expect(page.locator("#resume-prompt-text")).toContainText(
      `Enter the session token to resume monitoring job ${jobId}`,
    );

    // Enter session token and resume
    await page.locator("#resume-token-input").fill(sessionToken);
    await page.locator("#resume-monitoring-button").click();

    // Monitoring view is reconstructed from the server
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(page.locator("#enqueued-job-id")).toHaveText(jobId);

    // Wait for the job to complete
    await expect(page.locator("#enqueued-job-state")).toHaveText("completed", { timeout: 120000 });

    const elapsedSeconds = ((Date.now() - start) / 1000).toFixed(1);
    console.log(`[R2 MEASURED RUNTIME] Refresh and completed job: ${elapsedSeconds} seconds`);
  });

  test("R3 (REAL worker): cancel a running job: cancel_requested then terminal state, polling stops", async ({ page }) => {
    test.setTimeout(90_000);
    const start = Date.now();

    await setupRegressionDataset(page, "real_worker_r3.csv");
    await page.locator("#enqueue-experiment-button").click();
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();

    // Wait until job enters running state
    await expect(page.locator("#enqueued-job-state")).toHaveText("running", { timeout: 35000 });

    // Click cancel button
    await expect(page.locator("#cancel-job-button")).toBeVisible();
    await page.locator("#cancel-job-button").click();

    // Cancel requested badge is displayed from server
    await expect(page.locator("#job-cancel-requested")).toBeVisible({ timeout: 10000 });

    let pollsAfterTerminal = 0;
    let isCancelledTerminal = false;

    page.on("request", (req) => {
      if (
        req.url().includes("/api/v1/jobs/") &&
        !req.url().endsWith("/cancel") &&
        req.method() === "GET"
      ) {
        if (isCancelledTerminal) {
          pollsAfterTerminal++;
        }
      }
    });

    // Polling continues until worker acknowledges and transitions to cancelled terminal state
    await expect(page.locator("#enqueued-job-state")).toHaveText("cancelled", { timeout: 30000 });
    isCancelledTerminal = true;

    // Assert no GET /jobs/{id} requests after the terminal state for 3 seconds
    await page.waitForTimeout(3000);
    expect(pollsAfterTerminal).toBe(0);

    const elapsedSeconds = ((Date.now() - start) / 1000).toFixed(1);
    console.log(`[R3 MEASURED RUNTIME] Cancelled running job: ${elapsedSeconds} seconds`);
  });
});
