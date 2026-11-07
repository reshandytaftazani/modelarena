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
  const sample = fn(0);
  const headers = Object.keys(sample);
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
  // MANDATORY: Set MODELARENA_HOME to a temporary directory under %TEMP%
  tempModelArenaHome = fs.mkdtempSync(
    path.join(os.tmpdir(), "modelarena-e2e-temp-"),
  );
  console.log("E2E MODELARENA_HOME:", tempModelArenaHome);
  console.log(
    "Is under os.tmpdir():",
    tempModelArenaHome.toLowerCase().startsWith(os.tmpdir().toLowerCase()),
  );

  apiPort = await getFreePort();
  apiBaseUrl = `http://127.0.0.1:${apiPort}`;

  const repoRoot = path.resolve(__dirname, "../../../../");

  apiProcess = spawn(
    "uv",
    [
      "run",
      "--locked",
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

  apiProcess.stderr?.on("data", () => {
    // stderr monitoring if needed
  });

  // Wait until session token is detected and server responds
  const start = Date.now();
  while (!tokenFound && Date.now() - start < 15000) {
    await new Promise((r) => setTimeout(r, 100));
  }

  if (!sessionToken) {
    throw new Error("Failed to capture session token from backend server.");
  }

  // Wait until API server is ready
  let ready = false;
  while (!ready && Date.now() - start < 20000) {
    try {
      const res = await fetch(`${apiBaseUrl}/health`, {
        headers: { "X-ModelArena-Token": sessionToken },
      });
      if (res.status === 200) {
        ready = true;
        break;
      }
    } catch {
      // Wait for server to come up
    }
    await new Promise((r) => setTimeout(r, 150));
  }

  if (!ready) {
    throw new Error("API server did not respond within 20 seconds.");
  }
});

test.afterAll(async () => {
  // Teardown: ensure the entire process tree is terminated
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

  // Remove temporary folder
  if (tempModelArenaHome && fs.existsSync(tempModelArenaHome)) {
    try {
      fs.rmSync(tempModelArenaHome, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error if locked
    }
  }
});

test.describe("D22b: Dataset Upload & Training-Only Profile Flow", () => {
  test("1. Valid flow: upload, structural preview, configuration, and training profile", async ({
    page,
  }) => {
    const csvContent = generateCsv(30, (i) => ({
      feature_a: (i * 1.5).toFixed(2),
      feature_b: (i * 2.5).toFixed(2),
      target_num: ((i + 1) * 10).toFixed(1),
    }));

    const filePath = path.join(tempModelArenaHome, "valid_data.csv");
    fs.writeFileSync(filePath, csvContent);

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}`,
    );

    // Verify connection success
    await page.locator("#check-health-button").click();
    await expect(page.locator("text=Storage Status:")).toBeVisible();

    // 1. Upload CSV
    await page.locator("#dataset-file-input").setInputFiles(filePath);
    await page.locator("#upload-button").click();

    // 2. Structural Preview from server response
    await expect(page.locator("#structural-preview-card")).toBeVisible();
    await expect(page.locator("#dataset-row-count")).toContainText("30 rows");
    await expect(page.locator("#dataset-columns-list")).toContainText(
      "feature_a",
    );
    await expect(page.locator("#dataset-columns-list")).toContainText(
      "feature_b",
    );
    await expect(page.locator("#dataset-columns-list")).toContainText(
      "target_num",
    );

    // 3. Configuration
    await page.locator("#target-select").selectOption("target_num");
    await page.locator("#task-select").selectOption("regression");
    await page.locator("#submit-config-button").click();

    // 4. Training-Only Data Profile
    await expect(page.locator("#training-profile-card")).toBeVisible();
    await expect(page.locator("#partition-badge")).toContainText(
      "Partition: training",
    );
    // 30 rows with default 20% holdout = 24 training rows
    await expect(page.locator("#profile-row-count")).toContainText("24 rows");
    await expect(page.locator("#profile-feature-count")).toContainText("2 features");
  });

  test("2. Server validation error displayed on invalid configuration", async ({
    page,
  }) => {
    // Dataset with constant target (all same value) -> rejected by server
    const csvContent = generateCsv(25, (i) => ({
      x: i,
      y: i * 2,
      constant_target: 42,
    }));

    const filePath = path.join(tempModelArenaHome, "constant_target.csv");
    fs.writeFileSync(filePath, csvContent);

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}`,
    );

    await page.locator("#dataset-file-input").setInputFiles(filePath);
    await page.locator("#upload-button").click();
    await expect(page.locator("#structural-preview-card")).toBeVisible();

    await page.locator("#target-select").selectOption("constant_target");
    await page.locator("#task-select").selectOption("regression");
    await page.locator("#submit-config-button").click();

    // Verify raw server validation error is displayed
    await expect(page.locator("#config-error")).toBeVisible();
    await expect(page.locator("#config-error")).toContainText(
      "constant_target",
    );
    await expect(page.locator("#training-profile-card")).not.toBeVisible();
  });

  test("3. Duplicate risk acknowledgement with differing targets", async ({
    page,
  }) => {
    // Dataset with repeated feature rows but differing targets
    const lines = [
      "feat1,feat2,target_diff",
      "10,20,100",
      "10,20,999", // same features (10, 20), different target (100 vs 999)
      "30,40,300",
      "30,40,888", // same features (30, 40), different target (300 vs 888)
    ];
    for (let i = 5; i < 30; i++) {
      lines.push(`${i * 10},${i * 20},${i * 100}`);
    }
    const csvContent = lines.join("\n") + "\n";

    const filePath = path.join(tempModelArenaHome, "duplicate_diff_target.csv");
    fs.writeFileSync(filePath, csvContent);

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}`,
    );

    await page.locator("#dataset-file-input").setInputFiles(filePath);
    await page.locator("#upload-button").click();
    await expect(page.locator("#structural-preview-card")).toBeVisible();

    await page.locator("#target-select").selectOption("target_diff");
    await page.locator("#task-select").selectOption("regression");

    // Ensure checkbox is initially unchecked
    await expect(
      page.locator("#acknowledge-duplicates-checkbox"),
    ).not.toBeChecked();

    // Submit without acknowledging duplicates -> server must reject with warning
    await page.locator("#submit-config-button").click();

    // Verify duplicate risk warning is displayed
    await expect(page.locator("#duplicate-warning-alert")).toBeVisible();
    await expect(page.locator("#training-profile-card")).not.toBeVisible();

    // Now acknowledge duplicate risk
    await page.locator("#acknowledge-duplicates-checkbox").check();
    await expect(page.locator("#acknowledge-duplicates-checkbox")).toBeChecked();

    // Resubmit configuration
    await page.locator("#submit-config-button").click();

    // Training profile loaded successfully and detected conflicting label groups
    await expect(page.locator("#training-profile-card")).toBeVisible();
    await expect(page.locator("#partition-badge")).toContainText(
      "Partition: training",
    );
    await expect(page.locator("#dup-conflicting")).not.toHaveText("0");
  });

  test("4. Training partition label displayed and verified", async ({
    page,
  }) => {
    const csvContent = generateCsv(25, (i) => ({
      f_alpha: i * 2,
      f_beta: i * 3,
      target_val: i * 5 + 1,
    }));

    const filePath = path.join(tempModelArenaHome, "partition_test.csv");
    fs.writeFileSync(filePath, csvContent);

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}`,
    );

    await page.locator("#dataset-file-input").setInputFiles(filePath);
    await page.locator("#upload-button").click();
    await expect(page.locator("#structural-preview-card")).toBeVisible();

    await page.locator("#target-select").selectOption("target_val");
    await page.locator("#submit-config-button").click();

    await expect(page.locator("#training-profile-card")).toBeVisible();
    // Ensure training partition label is clearly visible
    const badge = page.locator("#partition-badge");
    await expect(badge).toBeVisible();
    await expect(badge).toHaveText("Partition: training");
  });

  test("5. Keyboard-only navigation with real Tab and focus assertion", async ({
    page,
  }) => {
    const csvContent = generateCsv(25, (i) => ({
      k_feat1: i,
      k_feat2: i * 3,
      k_target: i % 2 === 0 ? "1" : "0",
    }));

    const filePath = path.join(tempModelArenaHome, "keyboard_nav.csv");
    fs.writeFileSync(filePath, csvContent);

    await page.goto("/");

    // 1. Tab initially from document top to base URL input
    await page.keyboard.press("Tab");
    await expect(page.locator("#base-url-input")).toBeFocused();
    await page.keyboard.press("Control+A");
    await page.keyboard.type(apiBaseUrl);

    // 2. Tab to session token input
    await page.keyboard.press("Tab");
    await expect(page.locator("#token-input")).toBeFocused();
    await page.keyboard.type(sessionToken);

    // 3. Tab to Check Service Status button and press Enter
    await page.keyboard.press("Tab");
    await expect(page.locator("#check-health-button")).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page.locator("text=Storage Status:")).toBeVisible();

    // 4. Tab to file input
    await page.keyboard.press("Tab");
    await expect(page.locator("#dataset-file-input")).toBeFocused();
    // Programmatic note: setInputFiles is used because the OS-level native file picker
    // dialog is protected by browser security sandboxes and cannot be operated
    // via simulated keyboard keypresses.
    await page.locator("#dataset-file-input").setInputFiles(filePath);

    // 5. Tab to Upload CSV button and press Enter
    await page.keyboard.press("Tab");
    await expect(page.locator("#upload-button")).toBeFocused();
    await page.keyboard.press("Enter");

    await expect(page.locator("#structural-preview-card")).toBeVisible();

    // 6. Tab to target-select
    await page.keyboard.press("Tab");
    await expect(page.locator("#target-select")).toBeFocused();
    // Select target with keyboard arrow key
    await page.keyboard.press("ArrowDown");

    // 7. Tab to task-select
    await page.keyboard.press("Tab");
    await expect(page.locator("#task-select")).toBeFocused();
    // Select binary_classification with down arrow
    await page.keyboard.press("ArrowDown");
    await expect(page.locator("#task-select")).toHaveValue("binary_classification");

    // 8. Tab to positive-label-input (appears after binary_classification is selected)
    await page.keyboard.press("Tab");
    await expect(page.locator("#positive-label-input")).toBeFocused();
    await page.keyboard.type("1");

    // 9. Tab through feature controls until Submit Configuration button is focused
    while (
      (await page.evaluate(() => document.activeElement?.id)) !==
      "submit-config-button"
    ) {
      await page.keyboard.press("Tab");
    }
    await expect(page.locator("#submit-config-button")).toBeFocused();
    await page.keyboard.press("Enter");

    // Verify profile is displayed via keyboard-only flow
    await expect(page.locator("#training-profile-card")).toBeVisible();
    await expect(page.locator("#partition-badge")).toContainText(
      "Partition: training",
    );
  });

  test("6. No holdout preview and verified all recorded API requests", async ({
    page,
  }) => {
    const csvContent = generateCsv(30, (i) => ({
      col1: i,
      col2: i * 2,
      target: i * 10,
    }));

    const filePath = path.join(tempModelArenaHome, "holdout_check.csv");
    fs.writeFileSync(filePath, csvContent);

    // Record all outgoing API requests destined for backend
    const recordedRequests: Array<{ method: string; path: string; url: string }> =
      [];
    page.on("request", (req) => {
      try {
        const u = new URL(req.url());
        if (u.port === String(apiPort)) {
          recordedRequests.push({
            method: req.method(),
            path: u.pathname,
            url: req.url(),
          });
        }
      } catch {
        // Ignore invalid URLs
      }
    });

    await page.goto(
      `/?api=${encodeURIComponent(apiBaseUrl)}&token=${encodeURIComponent(sessionToken)}`,
    );

    await page.locator("#dataset-file-input").setInputFiles(filePath);
    await page.locator("#upload-button").click();
    await expect(page.locator("#structural-preview-card")).toBeVisible();

    await page.locator("#target-select").selectOption("target");
    await page.locator("#submit-config-button").click();
    await expect(page.locator("#training-profile-card")).toBeVisible();

    // Verify all recorded API requests match allowed routes whitelist
    expect(recordedRequests.length).toBeGreaterThan(0);
    const allowedPatterns = [
      /^GET \/health$/,
      /^POST \/api\/v1\/datasets$/,
      /^POST \/api\/v1\/datasets\/[0-9a-f-]+\/configurations$/,
      /^GET \/api\/v1\/configurations\/[0-9a-f-]+\/profile$/,
    ];

    for (const req of recordedRequests) {
      const signature = `${req.method} ${req.path}`;
      const isAllowed = allowedPatterns.some((pattern) =>
        pattern.test(signature),
      );
      expect(
        isAllowed,
        `Unauthorized request detected: ${signature} (${req.url})`,
      ).toBe(true);
    }

    // Verify full page text content
    const pageContent = await page.content();

    // MUST NOT contain holdout row preview data
    expect(pageContent.toLowerCase()).not.toContain("holdout preview");
    expect(pageContent.toLowerCase()).not.toContain("partition: holdout");
    expect(pageContent.toLowerCase()).not.toContain("partition holdout");
    expect(pageContent.toLowerCase()).not.toContain("pratinjau holdout");
    expect(pageContent.toLowerCase()).not.toContain("partisi: holdout");
    expect(pageContent.toLowerCase()).not.toContain("partisi holdout");

    // Holdout protection note must be visible
    await expect(page.locator("#holdout-protection-note")).toBeVisible();
  });

  test("7. Loopback host validation and token URL parameter scrub", async ({
    page,
  }) => {
    const evilHost = "http://evil.example:9999";
    const interceptedEvilRequests: string[] = [];

    page.on("request", (req) => {
      try {
        const u = new URL(req.url());
        if (u.hostname === "evil.example" || u.host.includes("evil.example")) {
          interceptedEvilRequests.push(req.url());
        }
      } catch {}
    });

    // Navigate to app with invalid baseUrl and token query params
    await page.goto(`/?api=${encodeURIComponent(evilHost)}&token=x`);

    // 1. Assert page.url() no longer contains "token=" after being read and scrubbed
    await expect.poll(() => page.url()).not.toContain("token=");
    expect(page.url()).not.toContain("token=");
    expect(page.url()).not.toContain("token=x");

    // 2. Click Check Service Status
    await page.locator("#check-health-button").click();

    // 3. UI displays loopback validation error
    await expect(page.locator("#connection-error")).toBeVisible();
    await expect(page.locator("#connection-error")).toContainText("loopback");

    // 4. Assert zero outgoing requests sent to evil host
    expect(interceptedEvilRequests.length).toBe(0);
  });
});
