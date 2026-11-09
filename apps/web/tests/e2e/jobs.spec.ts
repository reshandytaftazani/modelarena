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

function generateCsv(
  rows: number,
  fn: (i: number) => { [key: string]: string | number },
): string {
  const firstRow = fn(0);
  const headers = Object.keys(firstRow);
  const lines = [headers.join(",")];
  for (let i = 0; i < rows; i++) {
    const r = fn(i);
    lines.push(headers.map((h) => r[h]).join(","));
  }
  return lines.join("\n") + "\n";
}

let apiProcess: ChildProcess | null = null;
let apiPort: number = 0;
let apiBaseUrl: string = "";
let sessionToken: string = "";
let tempModelArenaHome: string = "";

test.beforeAll(async () => {
  test.setTimeout(45000);
  // MANDATORY: Set MODELARENA_HOME to a temporary directory under %TEMP%
  tempModelArenaHome = fs.mkdtempSync(
    path.join(os.tmpdir(), "modelarena-e2e-jobs-temp-"),
  );
  console.log("E2E MODELARENA_HOME:", tempModelArenaHome);

  apiPort = await getFreePort();
  apiBaseUrl = `http://127.0.0.1:${apiPort}`;

  const repoRoot = path.resolve(__dirname, "../../../../");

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
    console.error("API stderr:", chunk.toString());
  });

  const start = Date.now();
  while (!tokenFound && Date.now() - start < 35000) {
    await new Promise((r) => setTimeout(r, 100));
  }

  if (!sessionToken) {
    throw new Error("Failed to capture session token from backend server.");
  }

  let ready = false;
  while (!ready && Date.now() - start < 25000) {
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
});

test.afterAll(async () => {
  if (apiProcess && apiProcess.pid) {
    try {
      if (process.platform === "win32") {
        execSync(`taskkill /pid ${apiProcess.pid} /T /F`);
      } else {
        apiProcess.kill("SIGKILL");
      }
    } catch {
      // Process already terminated
    }
  }

  if (tempModelArenaHome && fs.existsSync(tempModelArenaHome)) {
    try {
      fs.rmSync(tempModelArenaHome, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error if locked
    }
  }
});

// Helper to upload and configure a dataset
async function setupConfiguredDataset(
  page: any,
  options: { task: "regression" | "binary_classification"; fileName: string },
) {
  const isBinary = options.task === "binary_classification";
  const csvContent = generateCsv(30, (i) => ({
    feature_1: (i * 1.2).toFixed(2),
    feature_2: (i * 2.4).toFixed(2),
    target_col: isBinary ? (i % 2 === 0 ? "1" : "0") : ((i + 1) * 10).toFixed(1),
  }));

  const filePath = path.join(tempModelArenaHome, options.fileName);
  fs.writeFileSync(filePath, csvContent);

  await page.goto(
    `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}`,
  );

  // Check health
  await page.locator("#check-health-button").click();
  await expect(page.locator("text=Storage Status:")).toBeVisible();

  // Upload CSV
  await page.locator("#dataset-file-input").setInputFiles(filePath);
  await page.locator("#upload-button").click();
  await expect(page.locator("#structural-preview-card")).toBeVisible();

  // Configure
  await page.locator("#target-select").selectOption("target_col");
  await page.locator("#task-select").selectOption(options.task);
  if (isBinary) {
    await page.locator("#positive-label-input").fill("1");
  }
  await page.locator("#submit-config-button").click();
  await expect(page.locator("#training-profile-card")).toBeVisible();
  await expect(page.locator("#experiment-config-card")).toBeVisible();
}

test.describe("D23a: Experiment Configuration & Enqueue", () => {
  test("1. Changed metric does not rewrite an existing result", async ({
    page,
  }) => {
    await setupConfiguredDataset(page, {
      task: "regression",
      fileName: "data_reg_metric.csv",
    });

    // Verify primary metric options and default direction
    await expect(page.locator("#primary-metric-select")).toBeVisible();
    await expect(page.locator("#primary-metric-select")).toHaveValue("rmse");
    await expect(page.locator("#metric-direction-badge")).toContainText("minimize");

    // Verify static resource limits panel text
    const resourceNotice = page.locator("#resource-limits-notice");
    await expect(resourceNotice).toContainText(
      "Compute threads: 4 (policy default, provisional, not measured)",
    );
    await expect(resourceNotice).toContainText(
      "System reserve: 4 GiB available RAM required to start a fit (jobs stop with resource_pressure below it)",
    );
    await expect(resourceNotice).toContainText(
      "Memory Cap: 4 GiB child RSS soft cap",
    );

    // Enqueue experiment with default rmse
    await page.locator("#enqueue-experiment-button").click();

    // Verify enqueued experiment card appears
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    const frozenMetric = await page
      .locator("#enqueued-primary-metric")
      .innerText();
    expect(frozenMetric.trim()).toBe("rmse");

    const experimentId = await page
      .locator("#enqueued-experiment-id")
      .innerText();
    expect(experimentId.trim().length).toBeGreaterThan(0);

    const jobId = await page.locator("#enqueued-job-id").innerText();
    expect(jobId.trim().length).toBeGreaterThan(0);

    // Now change the form primary metric select to mae
    await page.locator("#primary-metric-select").selectOption("mae");
    await expect(page.locator("#metric-direction-badge")).toContainText("minimize");

    // Verify frozen experiment card STILL displays rmse and the same experiment ID (not rewritten)
    await expect(page.locator("#enqueued-primary-metric")).toContainText("rmse");
    await expect(page.locator("#enqueued-experiment-id")).toContainText(
      experimentId.trim(),
    );
  });

  test("2. Double-click yields one job (single experiment and single job request)", async ({
    page,
  }) => {
    await setupConfiguredDataset(page, {
      task: "binary_classification",
      fileName: "data_bin_doubleclick.csv",
    });

    await expect(page.locator("#primary-metric-select")).toHaveValue("f1");
    await expect(page.locator("#metric-direction-badge")).toContainText("maximize");

    const enqueueButton = page.locator("#enqueue-experiment-button");
    await expect(enqueueButton).toBeEnabled();

    let experimentRequestCount = 0;
    let jobRequestCount = 0;
    page.on("request", (req) => {
      if (req.method() === "POST") {
        const url = req.url();
        if (url.includes("/api/v1/experiments") && !url.includes("/jobs")) {
          experimentRequestCount++;
        } else if (url.includes("/jobs")) {
          jobRequestCount++;
        }
      }
    });

    // Fast double click on enqueue button
    await enqueueButton.click({ clickCount: 2 });

    // Verify enqueued card is visible and button is disabled
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(enqueueButton).toBeDisabled();
    await expect(enqueueButton).toContainText("Experiment Enqueued");

    // Exactly one experiment and exactly one job request occurred
    expect(experimentRequestCount).toBe(1);
    expect(jobRequestCount).toBe(1);

    // Exactly one job was created and displayed
    const jobId = await page.locator("#enqueued-job-id").innerText();
    expect(jobId.trim().length).toBeGreaterThan(0);
    await expect(page.locator("#enqueued-job-state")).toContainText("queued");
  });

  test("3. Retry safety on failed job enqueuing reuses experiment ID", async ({
    page,
  }) => {
    await setupConfiguredDataset(page, {
      task: "regression",
      fileName: "data_reg_retry.csv",
    });

    let experimentRequestCount = 0;
    const jobRequests: { url: string; idempotencyKey?: string }[] = [];

    page.on("request", (req) => {
      if (req.method() === "POST") {
        const url = req.url();
        if (url.includes("/api/v1/experiments") && !url.includes("/jobs")) {
          experimentRequestCount++;
        } else if (url.includes("/jobs")) {
          let idempotencyKey: string | undefined;
          try {
            idempotencyKey = req.postDataJSON()?.idempotency_key;
          } catch {
            // non-json
          }
          jobRequests.push({ url, idempotencyKey });
        }
      }
    });

    let jobsCallCount = 0;
    await page.route("**/api/v1/experiments/*/jobs", async (route) => {
      if (route.request().method() === "POST") {
        jobsCallCount++;
        if (jobsCallCount === 1) {
          await route.fulfill({
            status: 500,
            contentType: "application/json",
            body: JSON.stringify({
              error: {
                code: "internal_error",
                message: "The request could not be completed.",
              },
            }),
          });
          return;
        }
      }
      await route.continue();
    });

    const enqueueButton = page.locator("#enqueue-experiment-button");
    await enqueueButton.click();

    // Verify error is displayed and no enqueued card appears
    await expect(page.locator("#enqueue-error")).toBeVisible();
    await expect(page.locator("#enqueue-error")).toContainText("internal_error");
    await expect(page.locator("#enqueue-error")).toContainText(
      "The request could not be completed.",
    );
    await expect(page.locator("#enqueued-experiment-card")).not.toBeVisible();

    // First attempt should have called experiments once and jobs once
    expect(experimentRequestCount).toBe(1);
    expect(jobRequests.length).toBe(1);
    const initialJobUrl = jobRequests[0].url;
    const initialIdempotencyKey = jobRequests[0].idempotencyKey;
    expect(initialIdempotencyKey).toBeTruthy();

    // Retry by clicking enqueue again
    await expect(enqueueButton).toBeEnabled();
    await enqueueButton.click();

    // After retry succeeds, job card is visible
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();
    await expect(enqueueButton).toBeDisabled();

    // Assert POST /api/v1/experiments was called once in total
    expect(experimentRequestCount).toBe(1);

    // Assert POST .../jobs was called twice in total and targeted the exact same experiment ID and idempotency key
    expect(jobRequests.length).toBe(2);
    expect(jobRequests[1].url).toBe(initialJobUrl);
    expect(jobRequests[1].idempotencyKey).toBe(initialIdempotencyKey);

    const displayedExpId = (
      await page.locator("#enqueued-experiment-id").innerText()
    ).trim();
    expect(initialJobUrl).toContain(displayedExpId);
  });

  test("4. Server rejection displays error code and message without job card", async ({
    page,
  }) => {
    await setupConfiguredDataset(page, {
      task: "regression",
      fileName: "data_reg_rejection.csv",
    });

    // Intercept POST /api/v1/experiments and return 422
    await page.route("**/api/v1/experiments", async (route) => {
      if (
        route.request().method() === "POST" &&
        !route.request().url().includes("/jobs")
      ) {
        await route.fulfill({
          status: 422,
          contentType: "application/json",
          body: JSON.stringify({
            error: {
              code: "invalid_experiment",
              message: "Request validation failed.",
            },
          }),
        });
        return;
      }
      await route.continue();
    });

    let jobRequestCount = 0;
    page.on("request", (req) => {
      if (req.method() === "POST" && req.url().includes("/jobs")) {
        jobRequestCount++;
      }
    });

    const enqueueButton = page.locator("#enqueue-experiment-button");
    await enqueueButton.click();

    // Assert the server's error (code and message) is displayed
    await expect(page.locator("#enqueue-error")).toBeVisible();
    await expect(page.locator("#enqueue-error")).toContainText("invalid_experiment");
    await expect(page.locator("#enqueue-error")).toContainText(
      "Request validation failed.",
    );

    // Assert no enqueued card appears and no job request was sent
    await expect(page.locator("#enqueued-experiment-card")).not.toBeVisible();
    await expect(enqueueButton).toBeEnabled();
    expect(jobRequestCount).toBe(0);
  });

  test("5. Task switch mismatch disables enqueue and preserves configuration options", async ({
    page,
  }) => {
    await setupConfiguredDataset(page, {
      task: "regression",
      fileName: "data_reg_taskswitch.csv",
    });

    const enqueueButton = page.locator("#enqueue-experiment-button");
    await expect(enqueueButton).toBeEnabled();

    // Submitted configuration is regression: metric options must be rmse and mae
    await expect(page.locator("#primary-metric-select")).toHaveValue("rmse");
    await expect(page.locator("#metric-direction-badge")).toContainText("minimize");

    const optionValues = await page
      .locator("#primary-metric-select option")
      .evaluateAll((opts) => opts.map((o) => (o as HTMLOptionElement).value));
    expect(optionValues).toEqual(["rmse", "mae"]);

    // Now change the form's task-select in section 3 to binary_classification WITHOUT resubmitting
    await page.locator("#task-select").selectOption("binary_classification");

    // Assert notice is visible
    await expect(page.locator("#task-mismatch-notice")).toBeVisible();
    await expect(page.locator("#task-mismatch-notice")).toContainText(
      "Configuration Task Mismatch",
    );

    // Assert enqueue control is disabled
    await expect(enqueueButton).toBeDisabled();

    // Assert primary metric options stay tied to the submitted configuration (regression: rmse, mae)
    const optionsAfterTaskChange = await page
      .locator("#primary-metric-select option")
      .evaluateAll((opts) => opts.map((o) => (o as HTMLOptionElement).value));
    expect(optionsAfterTaskChange).toEqual(["rmse", "mae"]);
    await expect(page.locator("#metric-direction-badge")).toContainText("minimize");

    // Switching task back to regression clears mismatch notice and re-enables enqueue
    await page.locator("#task-select").selectOption("regression");
    await expect(page.locator("#task-mismatch-notice")).not.toBeVisible();
    await expect(enqueueButton).toBeEnabled();
  });

  test("6. Invalid feasibility cannot queue", async ({ page }) => {
    await setupConfiguredDataset(page, {
      task: "regression",
      fileName: "data_reg_feasibility.csv",
    });

    let postRequests = 0;
    page.on("request", (req) => {
      if (req.method() === "POST" && req.url().includes("/api/v1/experiments")) {
        postRequests++;
      }
    });

    const seedInput = page.locator("#model-seed-input");
    const enqueueButton = page.locator("#enqueue-experiment-button");

    // Empty seed
    await seedInput.fill("");
    await expect(page.locator("#seed-error")).toBeVisible();
    await expect(enqueueButton).toBeDisabled();

    // Invalid negative seed
    await seedInput.fill("-1");
    await expect(page.locator("#seed-error")).toBeVisible();
    await expect(page.locator("#seed-error")).toContainText(
      "unsigned 32-bit integer",
    );
    await expect(enqueueButton).toBeDisabled();

    // Invalid overflow seed (> 2^32 - 1)
    await seedInput.fill("4294967296");
    await expect(page.locator("#seed-error")).toBeVisible();
    await expect(enqueueButton).toBeDisabled();

    // Floating point seed
    await seedInput.fill("3.14");
    await expect(page.locator("#seed-error")).toBeVisible();
    await expect(enqueueButton).toBeDisabled();

    // Reset to valid seed
    await seedInput.fill("42");
    await expect(page.locator("#seed-error")).not.toBeVisible();
    await expect(enqueueButton).toBeEnabled();

    // Verify enqueued card did not appear and no experiment requests were sent
    await expect(page.locator("#enqueued-experiment-card")).not.toBeVisible();
    expect(postRequests).toBe(0);
  });

  test("7. Worker-offline state is shown", async ({ page }) => {
    await setupConfiguredDataset(page, {
      task: "regression",
      fileName: "data_reg_offline.csv",
    });

    // In this test, no worker is running, so health worker status is not_detected
    await expect(page.locator("#worker-offline-alert")).toBeVisible();
    await expect(page.locator("#worker-offline-alert")).toContainText(
      "Worker Not Detected",
    );

    // Enqueue job
    await page.locator("#enqueue-experiment-button").click();
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();

    // Job state is honestly shown as queued
    await expect(page.locator("#enqueued-job-state")).toContainText("queued");

    // Honest worker offline note on job
    await expect(page.locator("#job-worker-offline-note")).toBeVisible();
    await expect(page.locator("#job-worker-offline-note")).toContainText(
      "No ETA or artificial progress is fabricated.",
    );

    // Verify no ETA or fabricated progress bar exists
    await expect(page.getByText("ETA", { exact: true })).not.toBeVisible();
    await expect(page.getByText("Estimated Time", { exact: false })).not.toBeVisible();
  });

  test("8. URL hash updates with non-secret IDs and token is never in hash or storage", async ({
    page,
  }) => {
    await setupConfiguredDataset(page, {
      task: "regression",
      fileName: "data_reg_hash.csv",
    });

    // Enqueue job
    await page.locator("#enqueue-experiment-button").click();
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();

    const experimentId = (
      await page.locator("#enqueued-experiment-id").innerText()
    ).trim();
    const jobId = (
      await page.locator("#enqueued-job-id").innerText()
    ).trim();

    // Check URL hash
    const currentUrl = page.url();
    const hash = await page.evaluate(() => window.location.hash);

    expect(hash).toContain("configId=");
    expect(hash).toContain(`experimentId=${experimentId}`);
    expect(hash).toContain(`jobId=${jobId}`);

    // Session token MUST NEVER be in the URL or hash
    expect(currentUrl).not.toContain(sessionToken);
    expect(hash).not.toContain(sessionToken);

    // Session token MUST NEVER be in localStorage or sessionStorage
    const storageCheck = await page.evaluate(() => {
      return {
        localKeys: Object.keys(localStorage),
        sessionKeys: Object.keys(sessionStorage),
      };
    });
    expect(storageCheck.localKeys.length).toBe(0);
    expect(storageCheck.sessionKeys.length).toBe(0);
  });

  test("9. Delayed create disables controls and preserves experiment parameters through retry", async ({
    page,
  }) => {
    await setupConfiguredDataset(page, {
      task: "regression",
      fileName: "data_reg_delayed.csv",
    });

    const metricSelect = page.locator("#primary-metric-select");
    const seedInput = page.locator("#model-seed-input");
    const enqueueButton = page.locator("#enqueue-experiment-button");

    let capturedJobBody: any = null;
    let capturedExpBody: any = null;

    page.on("request", (req) => {
      if (req.method() === "POST") {
        if (
          req.url().includes("/api/v1/experiments") &&
          !req.url().includes("/jobs")
        ) {
          try {
            capturedExpBody = req.postDataJSON();
          } catch {}
        } else if (req.url().includes("/jobs")) {
          try {
            capturedJobBody = req.postDataJSON();
          } catch {}
        }
      }
    });

    // Delay the first POST /api/v1/experiments response by about 1 s
    await page.route("**/api/v1/experiments", async (route) => {
      if (
        route.request().method() === "POST" &&
        !route.request().url().includes("/jobs")
      ) {
        await new Promise((r) => setTimeout(r, 1000));
      }
      await route.continue();
    });

    await enqueueButton.click();

    // During the delay, assert the metric select, the seed input and the enqueue control are disabled
    await expect(metricSelect).toBeDisabled();
    await expect(seedInput).toBeDisabled();
    await expect(enqueueButton).toBeDisabled();

    // After it finishes, assert enqueued card appears
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();

    // Assert the POST .../jobs body has a non-empty string idempotency_key
    expect(capturedJobBody).toBeTruthy();
    expect(typeof capturedJobBody.idempotency_key).toBe("string");
    expect(capturedJobBody.idempotency_key.trim().length).toBeGreaterThan(0);

    // Assert card shows the metric that was sent in the POST /api/v1/experiments body
    expect(capturedExpBody).toBeTruthy();
    const frozenMetric = (
      await page.locator("#enqueued-primary-metric").innerText()
    ).trim();
    expect(frozenMetric).toBe(capturedExpBody.primary_metric);

    // Also run the failed-then-retry variant and assert one experiment request in total
    await page.unroute("**/api/v1/experiments");

    await setupConfiguredDataset(page, {
      task: "regression",
      fileName: "data_reg_delayed_retry.csv",
    });

    let delayedExpCount = 0;
    let jobCallCount = 0;

    page.on("request", (req) => {
      if (
        req.method() === "POST" &&
        req.url().includes("/api/v1/experiments") &&
        !req.url().includes("/jobs")
      ) {
        delayedExpCount++;
      }
    });

    // Delay experiment create by 1s
    await page.route("**/api/v1/experiments", async (route) => {
      if (
        route.request().method() === "POST" &&
        !route.request().url().includes("/jobs")
      ) {
        await new Promise((r) => setTimeout(r, 1000));
      }
      await route.continue();
    });

    // Fail first POST .../jobs with 500
    await page.route("**/api/v1/experiments/*/jobs", async (route) => {
      if (route.request().method() === "POST") {
        jobCallCount++;
        if (jobCallCount === 1) {
          await route.fulfill({
            status: 500,
            contentType: "application/json",
            body: JSON.stringify({
              error: {
                code: "internal_error",
                message: "The request could not be completed.",
              },
            }),
          });
          return;
        }
      }
      await route.continue();
    });

    const retryBtn = page.locator("#enqueue-experiment-button");
    await retryBtn.click();

    // Verify error is displayed and button re-enabled
    await expect(page.locator("#enqueue-error")).toBeVisible();
    await expect(retryBtn).toBeEnabled();

    // Retry
    await retryBtn.click();
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();

    // Assert exactly one experiment request in total across failure and retry
    expect(delayedExpCount).toBe(1);
  });

  test("10. Neutral worker wording for unknown, available, and not_detected states", async ({
    page,
  }) => {
    // 1. Worker unknown: neutral wording, no "offline" in alert or job note
    await page.route("**/health", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          api_version: "v1",
          storage: "available",
          worker: "unknown",
        }),
      });
    });

    await setupConfiguredDataset(page, {
      task: "regression",
      fileName: "data_reg_worker_unknown.csv",
    });

    const alertNotice = page.locator("#worker-offline-alert");
    await expect(alertNotice).toBeVisible();
    await expect(alertNotice).toContainText(
      "Worker status unknown: the application could not determine whether a worker is running. A queued job stays queued until a worker claims it.",
    );
    await expect(alertNotice).not.toContainText("offline");

    await page.locator("#enqueue-experiment-button").click();
    await expect(page.locator("#enqueued-experiment-card")).toBeVisible();

    const jobNote = page.locator("#job-worker-offline-note");
    await expect(jobNote).toBeVisible();
    await expect(jobNote).toContainText(
      "Worker status unknown: the application could not determine whether a worker is running. A queued job stays queued until a worker claims it.",
    );
    await expect(jobNote).not.toContainText("offline");

    // 2. Worker available: no warning
    await page.unroute("**/health");
    await page.route("**/health", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          api_version: "v1",
          storage: "available",
          worker: "available",
        }),
      });
    });

    await page.locator("#check-health-button").click();
    await expect(page.locator("#worker-offline-alert")).not.toBeVisible();
    await expect(page.locator("#job-worker-offline-note")).not.toBeVisible();

    // 3. Worker not_detected: existing wording
    await page.unroute("**/health");
    await page.route("**/health", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          api_version: "v1",
          storage: "available",
          worker: "not_detected",
        }),
      });
    });

    await page.locator("#check-health-button").click();
    await expect(page.locator("#worker-offline-alert")).toBeVisible();
    await expect(page.locator("#worker-offline-alert")).toContainText(
      "Worker Not Detected",
    );
    await expect(page.locator("#job-worker-offline-note")).toBeVisible();
    await expect(page.locator("#job-worker-offline-note")).toContainText(
      "Worker is offline (not_detected)",
    );
  });
});
