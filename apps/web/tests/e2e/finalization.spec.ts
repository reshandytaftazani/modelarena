import { test, expect } from "@playwright/test";
import { spawn, ChildProcess, execSync, execFileSync } from "child_process";
import * as fs from "fs";
import * as path from "path";
import * as os from "os";
import * as net from "net";
import { fileURLToPath, pathToFileURL } from "url";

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
let apiPort: number = 0;
let apiBaseUrl: string = "";
let sessionToken: string = "";
let tempModelArenaHome: string = "";

test.beforeAll(async () => {
  test.setTimeout(60000);

  // Set MODELARENA_HOME to a temporary directory under %TEMP%
  tempModelArenaHome = fs.mkdtempSync(
    path.join(os.tmpdir(), "modelarena-e2e-finalization-temp-"),
  );
  console.log("E2E Mocked MODELARENA_HOME:", tempModelArenaHome);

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
  console.log("Mocked API server running in", tempModelArenaHome);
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

// ==============================================================================
// MOCKED TEST SUITE
// ==============================================================================
test.describe("D25a: Mocked Finalization & Report Tests", () => {
  const testJobId = "11111111-1111-1111-1111-111111111111";
  const testExpId = "22222222-2222-2222-2222-222222222222";
  const candidateIdA = "33333333-3333-3333-3333-333333333331";
  const candidateIdB = "33333333-3333-3333-3333-333333333332";
  const validDigestA = "a".repeat(64);
  const validDigestB = "b".repeat(64);

  const mockCandidateA = {
    candidate_id: candidateIdA,
    candidate_digest: validDigestA,
    task: "regression",
    family: "ridge",
    model_seed: 42,
    split_sha256: "s".repeat(64),
    primary_metric: "RMSE",
    direction: "minimize",
    expected_fold_indices: [0, 1, 2, 3, 4],
    folds: [],
    summary: [{ name: "RMSE", mean: 0.1234, std: 0.01, valid_folds: 5, reason: null }],
    total_seconds: 1.5,
    run_config: null,
    diagnostics: null,
    eligible: true,
  };

  const mockCandidateB = {
    candidate_id: candidateIdB,
    candidate_digest: validDigestB,
    task: "regression",
    family: "dummy",
    model_seed: 42,
    split_sha256: "s".repeat(64),
    primary_metric: "RMSE",
    direction: "minimize",
    expected_fold_indices: [0, 1, 2, 3, 4],
    folds: [],
    summary: [{ name: "RMSE", mean: 0.5678, std: 0.02, valid_folds: 5, reason: null }],
    total_seconds: 0.5,
    run_config: null,
    diagnostics: null,
    eligible: true,
  };

  async function setupMockCvContext(
    page: any,
    options: {
      jobId?: string;
      expId?: string;
      primaryMetric?: string;
      direction?: "minimize" | "maximize";
      ranked?: Array<{
        candidate_id: string;
        family: string;
        mean: number;
        std: number;
        mean_fit_seconds: number;
        baseline_delta: number;
        tied: boolean;
      }>;
      candidates?: Array<{ candidate_id: string; [key: string]: any }>;
    } = {},
  ) {
    const jobId = options.jobId || testJobId;
    const expId = options.expId || testExpId;
    const primaryMetric = options.primaryMetric || "RMSE";
    const direction = options.direction || "minimize";
    const ranked = options.ranked || [
      { candidate_id: candidateIdA, family: "ridge", mean: 0.1234, std: 0.01, mean_fit_seconds: 1.5, baseline_delta: -0.4444, tied: false },
      { candidate_id: candidateIdB, family: "dummy", mean: 0.5678, std: 0.02, mean_fit_seconds: 0.5, baseline_delta: 0.0, tied: false },
    ];
    const candidates = options.candidates || [mockCandidateA, mockCandidateB];

    // CV Job completed
    await page.route(`**/api/v1/jobs/${jobId}`, async (route: any) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: jobId,
          experiment_id: expId,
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

    // Leaderboard
    await page.route(`**/api/v1/experiments/${expId}/leaderboard`, async (route: any) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          experiment_id: expId,
          job_id: jobId,
          primary_metric: primaryMetric,
          direction: direction,
          ranked,
          unranked: [],
          partition: "out_of_fold_training",
        },
      });
    });

    // Candidates
    for (const cand of candidates) {
      await page.route(`**/api/v1/candidates/${cand.candidate_id}`, async (route: any) => {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: cand,
        });
      });
    }
  }

  test("(M1) [MOCKED] acknowledgement gating, rapid-click request count, and frozen submission payload", async ({
    page,
  }) => {
    await setupMockCvContext(page);

    // Final job route for reserved status
    await page.route(`**/api/v1/jobs/fin-job-1`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: "fin-job-1",
          experiment_id: testExpId,
          kind: "finalization",
          state: "queued",
          cancel_requested: false,
          stage: "reserving",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    // Finalization reservation tracking (unified GET and POST)
    let reserveRequestCount = 0;
    let submittedPayload: Record<string, unknown> | null = null;
    let isReserved = false;
    let releaseReservation!: () => void;
    const reservationGate = new Promise<void>((resolve) => {
      releaseReservation = resolve;
    });
    await page.route(`**/api/v1/experiments/${testExpId}/finalization`, async (route) => {
      const method = route.request().method();
      if (method === "GET") {
        if (!isReserved) {
          await route.fulfill({
            status: 200,
            contentType: "application/json",
            json: {
              scope_id: "scope-1",
              state: "unselected",
              finalization_id: null,
              experiment_id: testExpId,
              candidate_id: null,
              candidate_digest: null,
              job_id: null,
              evaluation_started_at: null,
              audit: [],
              result: null,
            },
          });
        } else {
          await route.fulfill({
            status: 200,
            contentType: "application/json",
            json: {
              scope_id: "scope-1",
              state: "refitting",
              finalization_id: "fin-1",
              experiment_id: testExpId,
              candidate_id: candidateIdA,
              candidate_digest: validDigestA,
              job_id: "fin-job-1",
              evaluation_started_at: null,
              audit: [
                { occurred_at: new Date().toISOString(), actor: "user", event: "reservation_created" },
              ],
              result: null,
            },
          });
        }
      } else if (method === "POST") {
        reserveRequestCount++;
        submittedPayload = JSON.parse(route.request().postData() || "{}");
        isReserved = true;
        await reservationGate;
        await route.fulfill({
          status: 202,
          contentType: "application/json",
          json: {
            finalization_id: "fin-1",
            scope_id: "scope-1",
            experiment_id: testExpId,
            candidate_id: candidateIdA,
            candidate_digest: validDigestA,
            state: "refitting",
            primary_metric: "RMSE",
            primary_score: 0.1234,
            direction: "minimize",
            created_at: new Date().toISOString(),
            job_id: "fin-job-1",
            result: null,
          },
        });
      } else {
        await route.continue();
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    // CV Leaderboard visible
    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();

    // Opening comparison alone must NOT make finalization requests
    expect(reserveRequestCount).toBe(0);

    // Explicit action to open Final Evaluation
    await page.locator("#open-finalization-btn").click();
    await expect(page.locator("#final-evaluation-card")).toBeVisible();

    // Check candidate selection is present
    await expect(page.locator("#final-candidate-select")).toBeVisible();
    await expect(page.locator("#frozen-candidate-summary")).toBeVisible();
    await expect(page.locator("#final-candidate-id")).toHaveText(candidateIdA);
    await expect(page.locator("#final-candidate-digest")).toHaveText(validDigestA);

    // Acknowledgement gating: submit button disabled before checking checkbox
    const submitBtn = page.locator("#submit-finalization-btn");
    await expect(submitBtn).toBeDisabled();

    // Check acknowledgement checkbox
    await page.locator('[data-testid="final-acknowledge-checkbox"]').check();
    await expect(submitBtn).toBeEnabled();

    // Submit rapid native clicks while the reservation response is held.
    try {
      await submitBtn.evaluate((element) => {
        if (!(element instanceof HTMLButtonElement) || element.disabled) {
          throw new Error("Finalization button is not enabled");
        }
        element.click();
        element.click();
        element.click();
      });
      await expect.poll(() => reserveRequestCount).toBe(1);
      await expect(submitBtn).toBeDisabled();
    } finally {
      releaseReservation();
    }

    // Wait for submission to complete
    await expect(page.locator("#final-status-badge")).toHaveText("refitting");

    // Exactly ONE request made
    expect(reserveRequestCount).toBe(1);

    // Verify frozen payload was passed unchanged without JS digest recomputation
    expect(submittedPayload).not.toBeNull();
    expect(submittedPayload?.candidate_id).toBe(candidateIdA);
    expect(submittedPayload?.expected_digest).toBe(validDigestA);
    expect(submittedPayload?.acknowledge).toBe(true);
    expect(typeof submittedPayload?.idempotency_key).toBe("string");
  });

  test("(M2) [MOCKED] pre-start retry with stable key after forced failure", async ({
    page,
  }) => {
    await setupMockCvContext(page);

    // Final jobs for failed and retry
    await page.route(`**/api/v1/jobs/fin-job-failed`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: "fin-job-failed",
          experiment_id: testExpId,
          kind: "finalization",
          state: "failed",
          cancel_requested: false,
          stage: "refitting",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: "Transient worker spawn failure",
          progress: null,
        },
      });
    });

    await page.route(`**/api/v1/jobs/fin-job-retry-2`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: "fin-job-retry-2",
          experiment_id: testExpId,
          kind: "finalization",
          state: "queued",
          cancel_requested: false,
          stage: "refitting",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: null,
          progress: null,
        },
      });
    });

    let isRetried = false;
    // Status returns retryable_pre_evaluation initially and after failed retry; refitting after successful retry
    await page.route(`**/api/v1/experiments/${testExpId}/finalization`, async (route) => {
      if (route.request().method() === "GET") {
        if (!isRetried) {
          await route.fulfill({
            status: 200,
            contentType: "application/json",
            json: {
              scope_id: "scope-1",
              state: "retryable_pre_evaluation",
              finalization_id: "fin-1",
              experiment_id: testExpId,
              candidate_id: candidateIdA,
              candidate_digest: validDigestA,
              job_id: "fin-job-failed",
              evaluation_started_at: null,
              audit: [
                { occurred_at: "2026-11-10T10:00:00Z", actor: "user", event: "reservation_created" },
                { occurred_at: "2026-11-10T10:01:00Z", actor: "supervisor", event: "refit_failed_pre_evaluation" },
              ],
              result: null,
            },
          });
        } else {
          await route.fulfill({
            status: 200,
            contentType: "application/json",
            json: {
              scope_id: "scope-1",
              state: "refitting",
              finalization_id: "fin-1",
              experiment_id: testExpId,
              candidate_id: candidateIdA,
              candidate_digest: validDigestA,
              job_id: "fin-job-retry-2",
              evaluation_started_at: null,
              audit: [
                { occurred_at: "2026-11-10T10:00:00Z", actor: "user", event: "reservation_created" },
                { occurred_at: "2026-11-10T10:01:00Z", actor: "supervisor", event: "refit_failed_pre_evaluation" },
                { occurred_at: new Date().toISOString(), actor: "service", event: "finalization_retried" },
              ],
              result: null,
            },
          });
        }
      } else {
        await route.continue();
      }
    });

    const retryKeys: string[] = [];
    let retryAttempt = 0;

    await page.route(`**/api/v1/experiments/${testExpId}/finalization/retry`, async (route) => {
      retryAttempt++;
      const body = JSON.parse(route.request().postData() || "{}");
      retryKeys.push(body.idempotency_key);

      if (retryAttempt === 1) {
        // First attempt fails with 500
        await route.fulfill({
          status: 500,
          contentType: "application/json",
          json: {
            error: {
              code: "worker_failed",
              message: "Transient worker spawn failure",
              details: [],
              request_id: "req-err-1",
            },
          },
        });
      } else {
        // Second attempt succeeds
        isRetried = true;
        await route.fulfill({
          status: 202,
          contentType: "application/json",
          json: {
            job_id: "fin-job-retry-2",
            experiment_id: testExpId,
            kind: "finalization",
            state: "queued",
            cancel_requested: false,
            stage: "refitting",
            created_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
            heartbeat_at: null,
            safe_error: null,
          },
        });
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await page.locator("#open-finalization-btn").click();
    await expect(page.locator("#final-evaluation-card")).toBeVisible();

    // Verify retry alert is displayed and retry button is present
    await expect(page.locator("#finalization-retry-card")).toBeVisible();
    const retryBtn = page.locator("#retry-finalization-btn");
    await expect(retryBtn).toBeVisible();

    // Candidate selection dropdown is hidden/frozen because selection cannot be switched
    await expect(page.locator("#final-candidate-select")).not.toBeVisible();

    // Click retry (Attempt 1 fails)
    await retryBtn.click();
    await expect(page.locator("#finalization-error")).toBeVisible();
    await expect(page.locator("#finalization-error")).toContainText("worker_failed");

    // Click retry again (Attempt 2 succeeds)
    await retryBtn.click();
    await expect(page.locator("#final-status-badge")).toHaveText("refitting");

    // Both attempts must have used the EXACT SAME non-empty stable idempotency key
    expect(retryKeys.length).toBe(2);
    expect(retryKeys[0].length).toBeGreaterThan(0);
    expect(retryKeys[0]).toBe(retryKeys[1]);
  });

  test("(M3) [MOCKED] post-start locks and prevention of selection switching", async ({
    page,
  }) => {
    await setupMockCvContext(page);

    // Final job
    await page.route(`**/api/v1/jobs/fin-job-crash`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: "fin-job-crash",
          experiment_id: testExpId,
          kind: "finalization",
          state: "failed",
          cancel_requested: false,
          stage: "evaluating",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          heartbeat_at: null,
          safe_error: "Hardware breach during holdout evaluation",
          progress: null,
        },
      });
    });

    // Status returns locked_failed with durable evaluation_started_at
    await page.route(`**/api/v1/experiments/${testExpId}/finalization`, async (route) => {
      if (route.request().method() === "GET") {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            scope_id: "scope-1",
            state: "locked_failed",
            finalization_id: "fin-1",
            experiment_id: testExpId,
            candidate_id: candidateIdA,
            candidate_digest: validDigestA,
            job_id: "fin-job-crash",
            evaluation_started_at: "2026-11-10T10:05:00Z",
            audit: [
              { occurred_at: "2026-11-10T10:00:00Z", actor: "user", event: "reservation_created" },
              { occurred_at: "2026-11-10T10:05:00Z", actor: "supervisor", event: "evaluation_started" },
            ],
            result: null,
          },
        });
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await page.locator("#open-finalization-btn").click();
    await expect(page.locator("#final-evaluation-card")).toBeVisible();

    // Assert post-start locks:
    // 1. Alert informs user evaluation opportunity was consumed
    await expect(page.locator("#finalization-locked-failed")).toBeVisible();

    // 2. No retry button
    await expect(page.locator("#retry-finalization-btn")).not.toBeVisible();

    // 3. No selection switching dropdown
    await expect(page.locator("#final-candidate-select")).not.toBeVisible();

    // 4. No submit button
    await expect(page.locator("#submit-finalization-btn")).not.toBeVisible();

    // 5. Frozen candidate summary remains displayed as locked
    await expect(page.locator("#frozen-candidate-summary")).toBeVisible();
    await expect(page.locator("#final-candidate-id")).toHaveText(candidateIdA);
  });

  test("(M4) [MOCKED] obsolete responses and manual reconnect", async ({ page }) => {
    await setupMockCvContext(page);

    let returnFailure = true;

    await page.route(`**/api/v1/experiments/${testExpId}/finalization`, async (route) => {
      if (route.request().method() === "GET") {
        if (returnFailure) {
          await route.abort("failed");
        } else {
          await route.fulfill({
            status: 200,
            contentType: "application/json",
            json: {
              scope_id: "scope-1",
              state: "unselected",
              finalization_id: null,
              experiment_id: testExpId,
              candidate_id: null,
              candidate_digest: null,
              job_id: null,
              evaluation_started_at: null,
              audit: [],
              result: null,
            },
          });
        }
      } else {
        await route.continue();
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await page.locator("#open-finalization-btn").click();

    // Polling failure triggers disconnection alert with reconnect button
    await expect(page.locator("#finalization-error")).toBeVisible();
    await expect(page.locator("#finalization-reconnect-btn")).toBeVisible();

    // Heal network and click reconnect
    returnFailure = false;
    await page.locator("#finalization-reconnect-btn").click();

    // Recovers successfully
    await expect(page.locator("#final-selection-section")).toBeVisible();
  });

  test("(M5) [MOCKED] classification matrix orientation, legacy sample absence, and unavailable error states", async ({
    page,
  }) => {
    const classificationJobId = "66666666-6666-6666-6666-666666666666";
    const classificationExpId = "44444444-4444-4444-4444-444444444444";
    const classificationCandId = "55555555-5555-5555-5555-555555555555";
    const classificationDigest = "c".repeat(64);

    const mockClassificationCandidate = {
      candidate_id: classificationCandId,
      candidate_digest: classificationDigest,
      task: "binary_classification",
      family: "logistic_regression",
      model_seed: 42,
      split_sha256: "s".repeat(64),
      primary_metric: "F1",
      direction: "maximize",
      expected_fold_indices: [0, 1, 2, 3, 4],
      folds: [],
      summary: [{ name: "F1", mean: 0.91, std: 0.02, valid_folds: 5, reason: null }],
      total_seconds: 0.8,
      run_config: null,
      diagnostics: null,
      eligible: true,
    };

    await setupMockCvContext(page, {
      jobId: classificationJobId,
      expId: classificationExpId,
      primaryMetric: "F1",
      direction: "maximize",
      ranked: [
        { candidate_id: classificationCandId, family: "logistic_regression", mean: 0.91, std: 0.02, mean_fit_seconds: 0.8, baseline_delta: 0.3, tied: false },
      ],
      candidates: [mockClassificationCandidate],
    });

    await page.route(`**/api/v1/jobs/fin-job-clf-1`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: "fin-job-clf-1",
          experiment_id: classificationExpId,
          kind: "finalization",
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

    // Final result with confusion matrix [[42, 8], [4, 46]]
    await page.route(`**/api/v1/experiments/${classificationExpId}/finalization`, async (route) => {
      if (route.request().method() === "GET") {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            scope_id: "scope-clf-1",
            state: "evaluated",
            finalization_id: "fin-clf-1",
            experiment_id: classificationExpId,
            candidate_id: classificationCandId,
            candidate_digest: classificationDigest,
            job_id: "fin-job-clf-1",
            evaluation_started_at: "2026-11-10T11:00:00Z",
            audit: [
              { occurred_at: "2026-11-10T11:00:00Z", actor: "user", event: "reservation_created" },
              { occurred_at: "2026-11-10T11:01:00Z", actor: "worker", event: "evaluated_publication" },
            ],
            result: {
              finalization_id: "fin-clf-1",
              scope_id: "scope-clf-1",
              experiment_id: classificationExpId,
              candidate_id: classificationCandId,
              candidate_digest: classificationDigest,
              task: "binary_classification",
              primary_metric: "F1",
              primary_score: 0.91,
              evaluation_seconds: 0.42,
              evaluated_at: "2026-11-10T11:01:00Z",
              metrics: {
                task: "binary_classification",
                sample_count: 100,
                metrics: [
                  { name: "F1", value: 0.8846, reason: null },
                  { name: "precision", value: 0.8519, reason: null },
                  { name: "recall", value: 0.9200, reason: null },
                  { name: "roc_auc", value: null, reason: "probabilities_unavailable" },
                ],
                confusion_matrix: [
                  [42, 8],
                  [4, 46],
                ],
              },
            },
          },
        });
      } else {
        await route.continue();
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${classificationJobId}&experimentId=${classificationExpId}`,
    );

    await page.locator("#open-finalization-btn").click();
    await expect(page.locator("#final-results-card")).toBeVisible();

    // 1. Verify Confusion Matrix orientation: Actual rows (0, 1), Predicted columns (0, 1)
    await expect(page.locator("#final-confusion-matrix")).toBeVisible();
    await expect(page.locator("#cm-cell-0-0")).toHaveText("42");
    await expect(page.locator("#cm-cell-0-1")).toHaveText("8");
    await expect(page.locator("#cm-cell-1-0")).toHaveText("4");
    await expect(page.locator("#cm-cell-1-1")).toHaveText("46");

    // 2. Verify scalar metrics display null reasons honestly
    await expect(page.locator("#final-metric-F1")).toHaveText("0.8846");
    await expect(page.locator("#final-metric-roc_auc")).toHaveText("null");
    await expect(page.locator("text=Unavailable (probabilities_unavailable)")).toBeVisible();
  });

  test("(M6) [MOCKED] CV ranking remains unchanged by final results", async ({
    page,
  }) => {
    // CV Leaderboard has Candidate A (#1, score 0.10) and Candidate B (#2, score 0.30)
    // Candidate B is finalized and gets final holdout score 0.05
    await setupMockCvContext(page, {
      jobId: testJobId,
      expId: testExpId,
      primaryMetric: "RMSE",
      direction: "minimize",
      ranked: [
        { candidate_id: candidateIdA, family: "ridge", mean: 0.10, std: 0.01, mean_fit_seconds: 1.0, baseline_delta: -0.40, tied: false },
        { candidate_id: candidateIdB, family: "dummy", mean: 0.30, std: 0.02, mean_fit_seconds: 0.5, baseline_delta: 0.0, tied: false },
      ],
      candidates: [mockCandidateA, mockCandidateB],
    });

    await page.route(`**/api/v1/jobs/fin-job-1`, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        json: {
          job_id: "fin-job-1",
          experiment_id: testExpId,
          kind: "finalization",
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

    let statusFetched = false;
    await page.route(`**/api/v1/experiments/${testExpId}/finalization`, async (route) => {
      if (route.request().method() === "GET") {
        statusFetched = true;
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            scope_id: "scope-1",
            state: "evaluated",
            finalization_id: "fin-1",
            experiment_id: testExpId,
            candidate_id: candidateIdB,
            candidate_digest: validDigestB,
            job_id: "fin-job-1",
            evaluation_started_at: "2026-11-10T10:00:00Z",
            audit: [],
            result: {
              finalization_id: "fin-1",
              scope_id: "scope-1",
              experiment_id: testExpId,
              candidate_id: candidateIdB,
              candidate_digest: validDigestB,
              task: "regression",
              primary_metric: "RMSE",
              primary_score: 0.30,
              evaluation_seconds: 0.5,
              evaluated_at: "2026-11-10T10:01:00Z",
              metrics: {
                task: "regression",
                sample_count: 50,
                metrics: [{ name: "RMSE", value: 0.05, reason: null }],
              },
            },
          },
        });
      } else {
        await route.continue();
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    // 1. Establish original CV order: candidate A/ridge before B/dummy and CV scores
    const rankedRows = page.locator("#ranked-candidates-table tbody tr");
    await expect(rankedRows.nth(0)).toContainText("ridge");
    await expect(rankedRows.nth(1)).toContainText("dummy");
    await expect(page.locator("#ranked-metric-ridge")).toContainText("0.1000");
    await expect(page.locator("#ranked-metric-dummy")).toContainText("0.3000");

    // 2. Explicitly open Final Evaluation
    await page.locator("#open-finalization-btn").click();

    // 3. Verify the mocked evaluated status was fetched and the final-results card is displayed
    await expect(page.locator("#final-results-card")).toBeVisible();
    expect(statusFetched).toBe(true);

    // 4. Assert the displayed final RMSE is 0.0500, proving the final result was actually rendered
    await expect(page.locator("#final-metric-RMSE")).toHaveText("0.0500");

    // 5. Verify the CV rows retain their original order and CV scores
    await expect(rankedRows.nth(0)).toContainText("ridge");
    await expect(rankedRows.nth(1)).toContainText("dummy");
    await expect(page.locator("#ranked-metric-ridge")).toContainText("0.1000");
    await expect(page.locator("#ranked-metric-dummy")).toContainText("0.3000");
    await expect(page.locator("#ranked-metric-dummy")).not.toContainText("0.0500");
  });

  test("(F1) [MOCKED] whitespace-only token edit during pending status request does not strand panel or discard response", async ({
    page,
  }) => {
    await setupMockCvContext(page);

    let releaseStatus!: () => void;
    const statusGate = new Promise<void>((resolve) => {
      releaseStatus = resolve;
    });

    let statusRequestStarted!: () => void;
    const statusStartedGate = new Promise<void>((resolve) => {
      statusRequestStarted = resolve;
    });

    let getRequestCount = 0;
    await page.route(`**/api/v1/experiments/${testExpId}/finalization`, async (route) => {
      if (route.request().method() === "GET") {
        getRequestCount++;
        statusRequestStarted();
        await statusGate;
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          json: {
            scope_id: "scope-1",
            state: "unselected",
            finalization_id: null,
            experiment_id: testExpId,
            candidate_id: null,
            candidate_digest: null,
            job_id: null,
            evaluation_started_at: null,
            audit: [],
            result: null,
          },
        });
      } else {
        await route.continue();
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}#jobId=${testJobId}&experimentId=${testExpId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();

    // Explicitly open Final Evaluation
    await page.locator("#open-finalization-btn").click();
    await expect(page.locator("#final-evaluation-card")).toBeVisible();
    await expect(page.locator("#finalization-loading")).toBeVisible();

    // Establish that the original GET has started before editing whitespace
    await statusStartedGate;
    expect(getRequestCount).toBe(1);

    try {
      // Whitespace-only edit during pending status request
      await page.locator("#token-input").fill(`${sessionToken} `);

      // Verify whitespace edits do not cause replacement GETs
      expect(getRequestCount).toBe(1);
    } finally {
      // Release the gate reliably in finally
      releaseStatus();
    }

    // Verify valid response is processed and panel renders selection section rather than being stranded
    await expect(page.locator("#final-selection-section")).toBeVisible();
    await expect(page.locator("#final-candidate-select")).toBeVisible();
    await expect(page.locator("#finalization-loading")).not.toBeVisible();
    await expect(page.locator("#finalization-error")).not.toBeVisible();

    // Further whitespace-only edits while panel is open do not cause replacement GETs or clear state
    await page.locator("#token-input").fill(`  ${sessionToken}  `);
    expect(getRequestCount).toBe(1);
    await expect(page.locator("#final-selection-section")).toBeVisible();
    await expect(page.locator("#final-candidate-select")).toBeVisible();
  });

  for (const outcome of ["success", "failure"] as const) {
    test(`(F2-${outcome}) [MOCKED] obsolete reconciliation cannot publish`, async ({ page }) => {
      await page.goto("/");
      await page.evaluate(async ({ experimentId, candidate, leaderboard }) => {
        // Use the same Vite-resolved React modules as the real component.
        const main = await (await fetch("/src/main.tsx")).text();
        const reactUrl = main.match(/from ["']([^"']*\/react\.js[^"']*)["']/)?.[1];
        const domUrl = main.match(/from ["']([^"']*\/react-dom_client\.js[^"']*)["']/)?.[1];
        if (!reactUrl || !domUrl) throw new Error("Vite React module imports not found");
        const React = (await import(/* @vite-ignore */ reactUrl)).default;
        const { createRoot } = (await import(/* @vite-ignore */ domUrl)).default;
        const componentUrl = "/src/features/finalization/FinalEvaluation.tsx";
        const { FinalEvaluation } = await import(/* @vite-ignore */ componentUrl);
        const { act } = React;
        (window as any).IS_REACT_ACT_ENVIRONMENT = true;

        const unselected = {
          scope_id: "scope-1", state: "unselected", finalization_id: null,
          experiment_id: experimentId, candidate_id: null, candidate_digest: null,
          job_id: null, evaluation_started_at: null, audit: [], result: null,
        };
        let release!: (value: unknown) => void;
        let reject!: (error: Error) => void;
        const reconciliation = new Promise((resolve, rejectPromise) => {
          release = resolve;
          reject = rejectPromise;
        });
        let started!: () => void;
        const reconciliationStarted = new Promise<void>((resolve) => { started = resolve; });
        let gets = 0;
        const published: string[] = [];
        const apiClient = {
          getCandidate: async () => candidate,
          reserveFinalization: async () => { throw new Error("reservation failed"); },
          getFinalizationStatus: () => {
            gets++;
            if (gets === 2) {
              started();
              return reconciliation;
            }
            return Promise.resolve(unselected);
          },
        };
        const container = document.createElement("div");
        document.body.replaceChildren(container);
        const root = createRoot(container);
        const render = (token: string) => root.render(React.createElement(FinalEvaluation, {
          experimentId, leaderboard, apiClient, token, isOpen: true,
          onToggleOpen: () => {}, onStatusChange: (status: any) => published.push(status.state),
        }));
        await act(async () => { render("old-token"); });
        (window as any).finalizationScenario = {
          act, root, render, reconciliationStarted, release, reject, published,
          stale: { ...unselected, state: "refitting", candidate_id: candidate.candidate_id },
        };
      }, {
        experimentId: testExpId,
        candidate: mockCandidateA,
        leaderboard: { ranked: [{ candidate_id: candidateIdA, family: "ridge" }] },
      });

      await expect(page.locator("#final-selection-section")).toBeVisible();
      await page.locator('[data-testid="final-acknowledge-checkbox"]').check();
      await expect(page.locator("#submit-finalization-btn")).toBeEnabled();
      await page.evaluate(async () => {
        const scenario = (window as any).finalizationScenario;
        const button = document.querySelector("#submit-finalization-btn") as HTMLButtonElement;
        // React's event dispatcher discards the handler's returned promise. Capture the
        // actual rendered handler so the test can await its entire async continuation.
        const propsKey = Object.keys(button).find((key) => key.startsWith("__reactProps$"));
        if (!propsKey) throw new Error("React button props not found");
        scenario.act(() => { scenario.submission = (button as any)[propsKey].onClick(); });
        await scenario.reconciliationStarted;
        await scenario.act(async () => { scenario.render("new-token"); });
      });
      await expect(page.locator("#final-selection-section")).toBeVisible();
      await page.evaluate(async (result) => {
        const scenario = (window as any).finalizationScenario;
        const before = scenario.published.slice();
        await scenario.act(async () => {
          if (result === "success") scenario.release(scenario.stale);
          else scenario.reject(new Error("reconciliation failed"));
          await scenario.submission;
        });
        (window as any).publicationBeforeRelease = before;
      }, outcome);

      expect(await page.evaluate(() => ({
        before: (window as any).publicationBeforeRelease,
        after: (window as any).finalizationScenario.published,
      }))).toEqual({ before: ["unselected", "unselected"], after: ["unselected", "unselected"] });
      await expect(page.locator("#final-selection-section")).toBeVisible();
      await expect(page.locator("#finalization-error")).not.toBeVisible();
      await page.evaluate(async () => {
        const scenario = (window as any).finalizationScenario;
        await scenario.act(async () => { scenario.root.unmount(); });
      });
    });
  }

});

// ==============================================================================
// REAL WORKER TEST SUITE
// ==============================================================================
test.describe("D25a: Real Worker Finalization & Report Tests", () => {
  let realWorkerHome: string = "";
  let realApiProcess: ChildProcess | null = null;
  let realWorkerProcess: ChildProcess | null = null;
  let realApiPort: number = 0;
  let realApiBaseUrl: string = "";
  let realToken: string = "";

  let realExperimentId: string = "";
  let realJobId: string = "";

  test.beforeAll(async ({ browser }) => {
    test.setTimeout(240000);

    // RAM precondition: fail loudly if < 6.5 GiB
    const freeMemBytes = os.freemem();
    const freeMemGiB = freeMemBytes / (1024 * 1024 * 1024);
    if (freeMemGiB < 6.5) {
      throw new Error(
        `close other applications: the real worker setup needs at least 6.5 GiB available RAM (current free: ${freeMemGiB.toFixed(2)} GiB)`,
      );
    }

    realWorkerHome = fs.mkdtempSync(
      path.join(os.tmpdir(), "modelarena-e2e-finalization-real-"),
    );
    console.log("REAL Worker MODELARENA_HOME:", realWorkerHome);

    realApiPort = await getFreePort();
    realApiBaseUrl = `http://127.0.0.1:${realApiPort}`;

    const repoRoot = path.resolve(__dirname, "../../../../");

    // Spawn API server
    realApiProcess = spawn(
      "uv",
      [
        "run",
        "--locked",
        "--no-sync",
        "python",
        "-m",
        "apps.api.server",
        "--port",
        String(realApiPort),
        "--ui-origin",
        "http://localhost:5173",
        "--ui-origin",
        "http://127.0.0.1:5173",
      ],
      {
        cwd: repoRoot,
        env: {
          ...process.env,
          MODELARENA_HOME: realWorkerHome,
        },
        stdio: ["pipe", "pipe", "pipe"],
      },
    );

    let tokenCaptured = false;
    realApiProcess.stdout?.on("data", (chunk: Buffer) => {
      const match = chunk.toString().match(/Session token:\s*([A-Za-z0-9_-]+)/);
      if (match) {
        realToken = match[1];
        tokenCaptured = true;
      }
    });

    const start = Date.now();
    while (!tokenCaptured && Date.now() - start < 35000) {
      await new Promise((r) => setTimeout(r, 100));
    }
    if (!realToken) {
      throw new Error("Failed to capture session token for real worker server.");
    }

    // Spawn worker runner in the same isolated home
    realWorkerProcess = spawn(
      "uv",
      ["run", "--locked", "python", "-m", "apps.api.workers.runner"],
      {
        cwd: repoRoot,
        env: {
          ...process.env,
          MODELARENA_HOME: realWorkerHome,
        },
        stdio: ["pipe", "pipe", "pipe"],
      },
    );

    // Wait for worker presence in /health
    let workerOnline = false;
    const workerStart = Date.now();
    while (!workerOnline && Date.now() - workerStart < 30000) {
      try {
        const res = await fetch(`${realApiBaseUrl}/health`, {
          headers: { "X-ModelArena-Token": realToken },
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

    // Execute CV experiment on 100-row fixture
    const csvContent = generate100RowRegressionCsv();
    const filePath = path.join(realWorkerHome, "fixture_finalization.csv");
    fs.writeFileSync(filePath, csvContent);

    const setupPage = await browser.newPage();
    await setupPage.goto(
      `/?api=${encodeURIComponent(realApiBaseUrl)}&token=${encodeURIComponent(realToken)}`,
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

    await setupPage.locator("#enqueue-experiment-button").click();
    await expect(setupPage.locator("#enqueued-experiment-card")).toBeVisible();

    realJobId = (await setupPage.locator("#enqueued-job-id").innerText()).trim();
    realExperimentId = (await setupPage.locator("#enqueued-experiment-id").innerText()).trim();

    // Wait for CV job to complete
    await expect(setupPage.locator("#enqueued-job-state")).toHaveText("completed", {
      timeout: 120000,
    });

    // Wait for CV leaderboard
    await expect(setupPage.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(setupPage.locator("#ranked-candidates-table")).toBeVisible();

    await setupPage.close();
    console.log(`[REAL WORKER SETUP] Completed experiment ${realExperimentId}, job ${realJobId}`);
  });

  test.afterAll(async () => {
    if (realWorkerProcess && realWorkerProcess.pid) {
      try {
        if (process.platform === "win32") {
          execSync(`taskkill /pid ${realWorkerProcess.pid} /T /F`);
        } else {
          realWorkerProcess.kill("SIGKILL");
        }
      } catch {
        // already stopped
      }
      realWorkerProcess = null;
    }

    if (realApiProcess && realApiProcess.pid) {
      try {
        if (process.platform === "win32") {
          execSync(`taskkill /pid ${realApiProcess.pid} /T /F`);
        } else {
          realApiProcess.kill("SIGKILL");
        }
      } catch {
        // already stopped
      }
      realApiProcess = null;
    }

    if (realWorkerHome && fs.existsSync(realWorkerHome)) {
      try {
        fs.rmSync(realWorkerHome, { recursive: true, force: true });
      } catch {
        // ignore
      }
    }
  });

  test("(R1) REAL: download CV-only ZIP and prove it causes no finalization POST", async ({
    page,
  }) => {
    test.setTimeout(60000);

    const postRequests: Array<{ url: string; method: string }> = [];
    page.on("request", (req) => {
      if (req.method() === "POST") {
        postRequests.push({ url: req.url(), method: req.method() });
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(realApiBaseUrl)}&token=${encodeURIComponent(realToken)}#jobId=${realJobId}&experimentId=${realExperimentId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(page.locator("#report-download-card")).toBeVisible();

    // Explicitly open Final Evaluation to obtain authoritative status
    await page.locator("#open-finalization-btn").click();
    await expect(page.locator("#final-evaluation-card")).toBeVisible();

    // Badge shows CV-only report
    await expect(page.locator("#report-holdout-badge")).toHaveText(
      "Holdout: Not evaluated (CV-only report)",
    );

    // Download CV-only ZIP
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.locator("#download-report-btn").click(),
    ]);

    const downloadPath = path.join(realWorkerHome, "cv_only_report.zip");
    await download.saveAs(downloadPath);

    expect(fs.existsSync(downloadPath)).toBe(true);
    expect(fs.statSync(downloadPath).size).toBeGreaterThan(0);

    // Prove downloading report caused NO finalization POST
    const finalizationPosts = postRequests.filter((r) => r.url.includes("/finalization"));
    expect(finalizationPosts.length).toBe(0);
  });

  test("(R2) REAL: explicit acknowledgement -> one finalization -> persisted evaluated result; compare displayed metrics/residuals with direct GET payload", async ({
    page,
  }) => {
    test.setTimeout(120000);

    await page.goto(
      `/?api=${encodeURIComponent(realApiBaseUrl)}&token=${encodeURIComponent(realToken)}#jobId=${realJobId}&experimentId=${realExperimentId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();

    // Explicitly open final evaluation
    await page.locator("#open-finalization-btn").click();
    await expect(page.locator("#final-evaluation-card")).toBeVisible();

    // Select candidate
    await expect(page.locator("#final-candidate-select")).toBeVisible();
    const selectedCandId = await page.locator("#final-candidate-select").inputValue();
    expect(selectedCandId.length).toBeGreaterThan(0);

    // Acknowledge one-time holdout evaluation
    await page.locator('[data-testid="final-acknowledge-checkbox"]').check();

    // Submit finalization
    await page.locator("#submit-finalization-btn").click();

    // Wait for final evaluation to finish and render evaluated results
    await expect(page.locator("#final-results-card")).toBeVisible({ timeout: 90000 });
    await expect(page.locator("#final-status-badge")).toHaveText("evaluated");

    // Fetch ground-truth finalization status directly from API
    const res = await fetch(
      `${realApiBaseUrl}/api/v1/experiments/${realExperimentId}/finalization`,
      {
        headers: { "X-ModelArena-Token": realToken },
      },
    );
    expect(res.status).toBe(200);
    const directStatus = await res.json();
    expect(directStatus.state).toBe("evaluated");
    expect(directStatus.result).not.toBeNull();

    const directResult = directStatus.result;

    // Compare displayed scalar metrics with direct GET payload
    for (const metric of directResult.metrics.metrics) {
      if (metric.value !== null && Number.isFinite(metric.value)) {
        const displayed = await page.locator(`#final-metric-${metric.name}`).innerText();
        expect(displayed).toBe(metric.value.toFixed(4));
      }
    }

    // Require direct evaluated result to be regression with nonempty residuals
    expect(directResult.task).toBe("regression");
    expect(Array.isArray(directResult.regression_residuals)).toBe(true);
    expect(directResult.regression_residuals.length).toBeGreaterThan(0);

    // Verify regression residuals displayed
    await expect(page.locator("#final-residuals-chart")).toBeVisible();
    await expect(page.locator("#final-residuals-table")).toBeVisible();
    await expect(page.locator("#final-residuals-disclosure")).toBeVisible();

    // Compare rendered table's prediction and residual cells with authoritative direct GET pairs
    const expectedResiduals: [number, number][] = directResult.regression_residuals.slice(0, 100);
    const residualRows = page.locator("#final-residuals-table tbody tr");
    await expect(residualRows).toHaveCount(expectedResiduals.length);

    for (let i = 0; i < expectedResiduals.length; i++) {
      const row = residualRows.nth(i);
      const cells = row.locator("td");
      await expect(cells.nth(1)).toHaveText(expectedResiduals[i][0].toFixed(4));
      await expect(cells.nth(2)).toHaveText(expectedResiduals[i][1].toFixed(4));
    }

    // Verify audit trail contains exactly one evaluation_started event
    const evalStartedEvents = directStatus.audit.filter((a: { event: string }) => a.event === "evaluation_started");
    expect(evalStartedEvents.length).toBe(1);
  });

  test("(R3) REAL: reopen after refresh and verify the same frozen identity/result", async ({
    page,
  }) => {
    test.setTimeout(60000);

    // Reload the page using URL hash (preserves CV job and experiment)
    await page.goto(
      `/?api=${encodeURIComponent(realApiBaseUrl)}&token=${encodeURIComponent(realToken)}#jobId=${realJobId}&experimentId=${realExperimentId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();

    // Reopen Final Evaluation
    await page.locator("#open-finalization-btn").click();
    await expect(page.locator("#final-results-card")).toBeVisible();
    await expect(page.locator("#final-status-badge")).toHaveText("evaluated");

    // Fetch ground-truth directly from API
    const res = await fetch(
      `${realApiBaseUrl}/api/v1/experiments/${realExperimentId}/finalization`,
      {
        headers: { "X-ModelArena-Token": realToken },
      },
    );
    const directStatus = await res.json();

    // Verify exact same candidate ID is displayed
    await expect(page.locator("#final-evaluated-candidate-id")).toHaveText(
      directStatus.candidate_id,
    );

    // Selection dropdown and submit buttons are NOT present (post-start locked)
    await expect(page.locator("#final-candidate-select")).not.toBeVisible();
    await expect(page.locator("#submit-finalization-btn")).not.toBeVisible();
    await expect(page.locator("#retry-finalization-btn")).not.toBeVisible();
  });

  test("(R4) REAL: download actual final ZIP, inspect members and verify report.html works offline", async ({
    page,
    browser,
  }) => {
    test.setTimeout(60000);

    await page.goto(
      `/?api=${encodeURIComponent(realApiBaseUrl)}&token=${encodeURIComponent(realToken)}#jobId=${realJobId}&experimentId=${realExperimentId}`,
    );

    await expect(page.locator("#cv-leaderboard-card")).toBeVisible();
    await expect(page.locator("#report-download-card")).toBeVisible();

    // Reopen Final Evaluation after navigation and wait for backend evaluated state
    await page.locator("#open-finalization-btn").click();
    await expect(page.locator("#final-evaluation-card")).toBeVisible();
    await expect(page.locator("#final-status-badge")).toHaveText("evaluated");

    await expect(page.locator("#report-holdout-badge")).toHaveText(
      "Holdout Evaluated (Complete Report)",
    );

    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.locator("#download-report-btn").click(),
    ]);

    const finalReportPath = path.join(realWorkerHome, "final_complete_report.zip");
    await download.saveAs(finalReportPath);

    expect(fs.existsSync(finalReportPath)).toBe(true);
    expect(fs.statSync(finalReportPath).size).toBeGreaterThan(0);

    // Inspect ZIP members using Python's built-in zipfile and extract report.html into temporary fixture home
    const inspectScript = `
import zipfile, sys, json
z = zipfile.ZipFile(sys.argv[1])
names = z.namelist()
assert "manifest.json" in names, "manifest.json missing"
assert "report.html" in names, "report.html missing"
assert "metrics.json" in names, "metrics.json missing"

html = z.read("report.html").decode("utf-8")
assert "<script" not in html.lower(), "external or embedded scripts detected in report.html"
assert "http://" not in html, "http references detected in report.html"
assert "https://" not in html, "https references detected in report.html"
assert "fonts.googleapis.com" not in html, "google fonts detected in report.html"

metrics = json.loads(z.read("metrics.json").decode("utf-8"))
assert "final_evaluation" in metrics, "final_evaluation missing in metrics.json"
assert metrics["final_evaluation"] is not None, "final_evaluation is None in metrics.json"

final_eval = metrics["final_evaluation"]
cid = final_eval["candidate_id"]
m_list = final_eval["result"]["metrics"]["metrics"]
valid_m = next(m for m in m_list if m.get("value") is not None)
m_name = valid_m["name"]
m_val_formatted = f"{valid_m['value']:.4f}"

z.extract("report.html", sys.argv[2])
print(f"AUTHORITATIVE_DATA:{json.dumps({'candidate_id': cid, 'metric_name': m_name, 'metric_value': m_val_formatted})}")
print("ZIP_INSPECTION_PASSED")
`;

    const extractedHtmlPath = path.join(realWorkerHome, "report.html");
    const repoRoot = path.resolve(__dirname, "../../../../");
    const output = execFileSync(
      "uv",
      [
        "run",
        "--locked",
        "--no-sync",
        "python",
        "-c",
        inspectScript,
        finalReportPath,
        realWorkerHome,
      ],
      { cwd: repoRoot, encoding: "utf-8" },
    );

    expect(output).toContain("ZIP_INSPECTION_PASSED");
    expect(fs.existsSync(extractedHtmlPath)).toBe(true);

    const match = output.match(/AUTHORITATIVE_DATA:(.+)/);
    expect(match).not.toBeNull();
    const authoritative = JSON.parse(match![1]);

    // Open actual extracted report.html in an offline browser context without networking
    const offlineContext = await browser.newContext({ offline: true });
    try {
      const offlinePage = await offlineContext.newPage();
      await offlinePage.goto(pathToFileURL(extractedHtmlPath).href);

      // Verify meaningful report content renders offline, including persisted final-evaluation content
      await expect(
        offlinePage.locator("h2", { hasText: "Final Holdout Evaluation Results" }),
      ).toBeVisible();
      await expect(
        offlinePage.locator("text=One-Time Locked Holdout Access"),
      ).toBeVisible();
      await expect(
        offlinePage.locator("text=Holdout Metric Summary"),
      ).toBeVisible();
      await expect(
        offlinePage.locator("text=Cross-Validation Leaderboard"),
      ).toBeVisible();

      const finalResults = offlinePage.locator("div.card").filter({
        has: offlinePage.getByRole("heading", { name: "Final Holdout Evaluation Results", exact: true }),
      });
      const selectedCandidate = finalResults.locator("div.stat-box").filter({
        has: offlinePage.getByText("Selected Candidate", { exact: true }),
      });
      await expect(selectedCandidate.locator("div.stat-value code")).toHaveText(authoritative.candidate_id);

      const metricTable = finalResults.locator("h3", { hasText: "Holdout Metric Summary" }).locator("+ table");
      const metricRow = metricTable.locator("tbody tr").filter({
        has: offlinePage.getByText(authoritative.metric_name, { exact: true }),
      });
      await expect(metricRow.locator("td.num")).toHaveText(authoritative.metric_value);
    } finally {
      await offlineContext.close();
    }
  });
});
