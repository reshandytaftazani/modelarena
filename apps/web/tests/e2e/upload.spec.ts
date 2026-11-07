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
  // WAJIB: Set MODELARENA_HOME ke folder sementara di bawah %TEMP%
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

  // Tunggu hingga session token terdeteksi dan server merespons
  const start = Date.now();
  while (!tokenFound && Date.now() - start < 15000) {
    await new Promise((r) => setTimeout(r, 100));
  }

  if (!sessionToken) {
    throw new Error("Gagal menangkap session token dari backend server.");
  }

  // Tunggu hingga server API siap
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
      // Tunggu server up
    }
    await new Promise((r) => setTimeout(r, 150));
  }

  if (!ready) {
    throw new Error("Server API tidak merespons dalam 20 detik.");
  }
});

test.afterAll(async () => {
  // Teardown: pastikan seluruh pohon proses berhenti
  if (apiProcess && apiProcess.pid) {
    try {
      if (process.platform === "win32") {
        execSync(`taskkill /pid ${apiProcess.pid} /T /F`);
      } else {
        apiProcess.kill("SIGKILL");
      }
    } catch {
      // Proses sudah mati
    }
  }

  // Hapus folder sementara
  if (tempModelArenaHome && fs.existsSync(tempModelArenaHome)) {
    try {
      fs.rmSync(tempModelArenaHome, { recursive: true, force: true });
    } catch {
      // Ignore cleanup error jika locked
    }
  }
});

test.describe("D22b: Dataset Upload & Training-Only Profile Flow", () => {
  test("1. Alur valid: unggah, pratinjau struktural, konfigurasi, dan profil training", async ({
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

    // Verifikasi koneksi berhasil
    await page.locator("#check-health-button").click();
    await expect(page.locator("text=Status Penyimpanan:")).toBeVisible();

    // 1. Unggah CSV
    await page.locator("#dataset-file-input").setInputFiles(filePath);
    await page.locator("#upload-button").click();

    // 2. Pratinjau Struktural dari respons server
    await expect(page.locator("#structural-preview-card")).toBeVisible();
    await expect(page.locator("#dataset-row-count")).toContainText("30 baris");
    await expect(page.locator("#dataset-columns-list")).toContainText(
      "feature_a",
    );
    await expect(page.locator("#dataset-columns-list")).toContainText(
      "feature_b",
    );
    await expect(page.locator("#dataset-columns-list")).toContainText(
      "target_num",
    );

    // 3. Konfigurasi
    await page.locator("#target-select").selectOption("target_num");
    await page.locator("#task-select").selectOption("regression");
    await page.locator("#submit-config-button").click();

    // 4. Profil Data Bagian Training Saja
    await expect(page.locator("#training-profile-card")).toBeVisible();
    await expect(page.locator("#partition-badge")).toContainText(
      "Partisi: training",
    );
    // 30 baris dengan holdout 20% default = 24 baris training
    await expect(page.locator("#profile-row-count")).toContainText("24 baris");
    await expect(page.locator("#profile-feature-count")).toContainText("2 fitur");
  });

  test("2. Galat validasi server tampil pada konfigurasi tidak valid", async ({
    page,
  }) => {
    // Dataset dengan target konstan (semua bernilai sama) -> ditolak server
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

    // Verifikasi galat validasi server tampil apa adanya
    await expect(page.locator("#config-error")).toBeVisible();
    await expect(page.locator("#config-error")).toContainText(
      "constant_target",
    );
    await expect(page.locator("#training-profile-card")).not.toBeVisible();
  });

  test("3. Pengakuan risiko duplikat dengan target berbeda", async ({
    page,
  }) => {
    // Dataset dengan baris fitur berulang namun target berbeda
    const lines = [
      "feat1,feat2,target_diff",
      "10,20,100",
      "10,20,999", // fitur sama (10, 20), target berbeda (100 vs 999)
      "30,40,300",
      "30,40,888", // fitur sama (30, 40), target berbeda (300 vs 888)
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

    // Pastikan belum dicentang
    await expect(
      page.locator("#acknowledge-duplicates-checkbox"),
    ).not.toBeChecked();

    // Kirim tanpa pengakuan duplikat -> server harus menolak dengan peringatan
    await page.locator("#submit-config-button").click();

    // Verifikasi peringatan risiko duplikat tampil
    await expect(page.locator("#duplicate-warning-alert")).toBeVisible();
    await expect(page.locator("#training-profile-card")).not.toBeVisible();

    // Sekarang akui risiko duplikat
    await page.locator("#acknowledge-duplicates-checkbox").check();
    await expect(page.locator("#acknowledge-duplicates-checkbox")).toBeChecked();

    // Kirim ulang konfigurasi
    await page.locator("#submit-config-button").click();

    // Profil training berhasil dimuat dan mendeteksi conflicting label groups
    await expect(page.locator("#training-profile-card")).toBeVisible();
    await expect(page.locator("#partition-badge")).toContainText(
      "Partisi: training",
    );
    await expect(page.locator("#dup-conflicting")).not.toHaveText("0");
  });

  test("4. Label partisi training tampil dan terverifikasi", async ({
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
    // Memastikan label partisi training terpampang jelas
    const badge = page.locator("#partition-badge");
    await expect(badge).toBeVisible();
    await expect(badge).toHaveText("Partisi: training");
  });

  test("5. Navigasi hanya dengan keyboard dengan Tab nyata dan penegasan fokus", async ({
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

    // 1. Tab pertama kali dari dokumen atas ke input base URL
    await page.keyboard.press("Tab");
    await expect(page.locator("#base-url-input")).toBeFocused();
    await page.keyboard.press("Control+A");
    await page.keyboard.type(apiBaseUrl);

    // 2. Tab ke input token sesi
    await page.keyboard.press("Tab");
    await expect(page.locator("#token-input")).toBeFocused();
    await page.keyboard.type(sessionToken);

    // 3. Tab ke tombol Periksa Status Layanan dan tekan Enter
    await page.keyboard.press("Tab");
    await expect(page.locator("#check-health-button")).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page.locator("text=Status Penyimpanan:")).toBeVisible();

    // 4. Tab ke input berkas
    await page.keyboard.press("Tab");
    await expect(page.locator("#dataset-file-input")).toBeFocused();
    // Catatan programmatic: setInputFiles digunakan karena kotak dialog file picker
    // sistem operasi dilindungi oleh sandbox keamanan peramban dan tidak dapat
    // dioperasikan melalui simulasi penekanan tombol keyboard.
    await page.locator("#dataset-file-input").setInputFiles(filePath);

    // 5. Tab ke tombol Unggah CSV dan tekan Enter
    await page.keyboard.press("Tab");
    await expect(page.locator("#upload-button")).toBeFocused();
    await page.keyboard.press("Enter");

    await expect(page.locator("#structural-preview-card")).toBeVisible();

    // 6. Tab ke target-select
    await page.keyboard.press("Tab");
    await expect(page.locator("#target-select")).toBeFocused();
    // Pilih target dengan tombol panah keyboard
    await page.keyboard.press("ArrowDown");

    // 7. Tab ke task-select
    await page.keyboard.press("Tab");
    await expect(page.locator("#task-select")).toBeFocused();
    // Pilih binary_classification dengan panah bawah keyboard
    await page.keyboard.press("ArrowDown");
    await expect(page.locator("#task-select")).toHaveValue("binary_classification");

    // 8. Tab ke positive-label-input (muncul setelah binary_classification dipilih)
    await page.keyboard.press("Tab");
    await expect(page.locator("#positive-label-input")).toBeFocused();
    await page.keyboard.type("1");

    // 9. Tab melewati kontrol fitur hingga tombol Kirim Konfigurasi terfokus
    while (
      (await page.evaluate(() => document.activeElement?.id)) !==
      "submit-config-button"
    ) {
      await page.keyboard.press("Tab");
    }
    await expect(page.locator("#submit-config-button")).toBeFocused();
    await page.keyboard.press("Enter");

    // Verifikasi profil berhasil ditampilkan hanya via alur keyboard
    await expect(page.locator("#training-profile-card")).toBeVisible();
    await expect(page.locator("#partition-badge")).toContainText(
      "Partisi: training",
    );
  });

  test("6. Tidak ada pratinjau holdout dan verifikasi semua request API yang terekam", async ({
    page,
  }) => {
    const csvContent = generateCsv(30, (i) => ({
      col1: i,
      col2: i * 2,
      target: i * 10,
    }));

    const filePath = path.join(tempModelArenaHome, "holdout_check.csv");
    fs.writeFileSync(filePath, csvContent);

    // Rekam semua request yang keluar menuju backend API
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
        // Abaikan URL tidak valid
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

    // Verifikasi semua request API yang terekam termasuk dalam rute yang diizinkan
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
        `Request tidak sah terdeteksi: ${signature} (${req.url})`,
      ).toBe(true);
    }

    // Verifikasi teks keseluruhan halaman
    const pageContent = await page.content();

    // TIDAK BOLEH ada pratinjau data baris holdout
    expect(pageContent.toLowerCase()).not.toContain("pratinjau holdout");
    expect(pageContent.toLowerCase()).not.toContain("holdout preview");
    expect(pageContent.toLowerCase()).not.toContain("partisi: holdout");
    expect(pageContent.toLowerCase()).not.toContain("partisi holdout");

    // Catatan perlindungan holdout harus ada
    await expect(page.locator("#holdout-protection-note")).toBeVisible();
  });

  test("7. Validasi host loopback dan pembersihan parameter token dari URL", async ({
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

    // Buka aplikasi dengan parameter baseUrl tidak valid dan token
    await page.goto(`/?api=${encodeURIComponent(evilHost)}&token=x`);

    // 1. Assert page.url() tidak lagi memuat "token=" setelah dibaca dan dibersihkan
    await expect.poll(() => page.url()).not.toContain("token=");
    expect(page.url()).not.toContain("token=");
    expect(page.url()).not.toContain("token=x");

    // 2. Klik periksa status
    await page.locator("#check-health-button").click();

    // 3. UI menampilkan galat loopback
    await expect(page.locator("#connection-error")).toBeVisible();
    await expect(page.locator("#connection-error")).toContainText("loopback");

    // 4. Assert sama sekali tidak ada request ke evil host
    expect(interceptedEvilRequests.length).toBe(0);
  });
});
