import React, { useState, useEffect } from "react";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Cpu,
  Key,
  Layers,
  Server,
  ShieldAlert,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from "recharts";
import { createApiClient, ApiError } from "./lib/api";
import type { HealthResponse } from "./lib/types";
import { Button } from "./components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "./components/ui/card";
import { Input } from "./components/ui/input";
import { Badge } from "./components/ui/badge";
import { Alert, AlertDescription, AlertTitle } from "./components/ui/alert";

const ILLUSTRATIVE_CHART_DATA = [
  { tahap: "Langkah 1", nilai: 0.82 },
  { tahap: "Langkah 2", nilai: 0.61 },
  { tahap: "Langkah 3", nilai: 0.47 },
  { tahap: "Langkah 4", nilai: 0.38 },
  { tahap: "Langkah 5", nilai: 0.32 },
];

export function App(): React.JSX.Element {
  const [token, setToken] = useState<string>(() => {
    return localStorage.getItem("modelarena_token") || "";
  });
  const [baseUrl, setBaseUrl] = useState<string>(() => {
    return localStorage.getItem("modelarena_base_url") || "http://127.0.0.1:8765";
  });
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(false);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    localStorage.setItem("modelarena_token", token);
  }, [token]);

  useEffect(() => {
    localStorage.setItem("modelarena_base_url", baseUrl);
  }, [baseUrl]);

  const checkHealth = async () => {
    if (!token.trim()) {
      setHealthError("Token sesi diperlukan untuk mengakses endpoint backend.");
      setHealth(null);
      return;
    }

    setHealthLoading(true);
    setHealthError(null);

    try {
      const client = createApiClient({
        baseUrl,
        getToken: () => token.trim(),
      });
      const data = await client.getHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      if (err instanceof ApiError) {
        setHealthError(`Error ${err.status} (${err.code}): ${err.message}`);
      } else if (err instanceof Error) {
        setHealthError(err.message);
      } else {
        setHealthError("Gagal menghubungi server loopback.");
      }
    } finally {
      setHealthLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
          <div className="flex items-center space-x-3">
            <div className="rounded-md bg-blue-600 p-2 text-white">
              <Cpu className="h-6 w-6" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-slate-900">
                ModelArena
              </h1>
              <p className="text-xs text-slate-500">
                Evaluasi Model Lokal CPU & Validasi Silang
              </p>
            </div>
          </div>
          <div className="flex items-center space-x-2">
            <Badge variant="outline" className="bg-slate-100 text-slate-700">
              CPU Lokal
            </Badge>
            <Badge variant="outline" className="bg-amber-50 text-amber-800 border-amber-300">
              Batas Sementara (Provisional)
            </Badge>
            <Badge variant="secondary">D22a Shell</Badge>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-6 py-8">
        <Alert variant="warning">
          <ShieldAlert className="h-4 w-4" />
          <AlertTitle className="font-semibold">
            Prinsip Lingkungan & Keterbatasan Proyek
          </AlertTitle>
          <AlertDescription className="mt-1 text-xs leading-relaxed text-amber-950">
            Aplikasi ini beroperasi murni secara lokal pada CPU perangkat operator tanpa
            ketergantungan layanan cloud atau pihak ketiga berbayar. Konfigurasi alokasi
            sumber daya bersifat sementara (provisional) dan belum terukur sebagai jaminan
            kapasitas. Protokol integritas melarang keras kebocoran data holdout ke antarmuka pengguna.
          </AlertDescription>
        </Alert>

        <div className="grid gap-6 md:grid-cols-2">
          <Card>
            <CardHeader>
              <div className="flex items-center space-x-2">
                <Key className="h-5 w-5 text-blue-600" />
                <CardTitle className="text-lg">Konfigurasi Sesi Lokal</CardTitle>
              </div>
              <CardDescription>
                Hubungkan antarmuka ke backend loopback lokal menggunakan token sesi
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <label className="text-xs font-semibold text-slate-700">
                  Alamat Server API (Loopback)
                </label>
                <Input
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                  placeholder="http://127.0.0.1:8765"
                  className="font-mono text-xs"
                />
              </div>

              <div className="space-y-2">
                <label className="text-xs font-semibold text-slate-700">
                  Token Sesi (X-ModelArena-Token)
                </label>
                <Input
                  type="password"
                  value={token}
                  onChange={(e) => setToken(e.target.value)}
                  placeholder="Salin token rahasia dari log terminal API"
                  className="font-mono text-xs"
                />
                <p className="text-[11px] text-slate-500">
                  Token acak dicetak di konsol terminal saat server API dijalankan.
                </p>
              </div>

              {healthError && (
                <Alert variant="destructive">
                  <AlertCircle className="h-4 w-4" />
                  <AlertTitle>Koneksi Gagal</AlertTitle>
                  <AlertDescription className="text-xs">
                    {healthError}
                  </AlertDescription>
                </Alert>
              )}

              {health && (
                <div className="rounded-md border bg-slate-50 p-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-600">Versi API:</span>
                    <span className="font-semibold text-slate-900">{health.api_version}</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-600">Status Penyimpanan:</span>
                    <span className="inline-flex items-center text-emerald-700 font-medium">
                      <CheckCircle2 className="mr-1 h-3.5 w-3.5" />
                      {health.storage}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-600">Status Pengawas Worker:</span>
                    <Badge variant={health.worker === "available" ? "default" : "secondary"}>
                      {health.worker}
                    </Badge>
                  </div>
                </div>
              )}
            </CardContent>
            <CardFooter>
              <Button
                onClick={checkHealth}
                disabled={healthLoading}
                className="w-full"
              >
                <Activity className="mr-2 h-4 w-4" />
                {healthLoading ? "Memeriksa Koneksi..." : "Periksa Status Layanan"}
              </Button>
            </CardFooter>
          </Card>

          <Card>
            <CardHeader>
              <div className="flex items-center space-x-2">
                <Layers className="h-5 w-5 text-indigo-600" />
                <CardTitle className="text-lg">Status Tahapan Pengerjaan</CardTitle>
              </div>
              <CardDescription>
                Peta implementasi modul ModelArena sesuai dokumen rencana
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <div className="rounded border border-blue-200 bg-blue-50/50 p-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-blue-900">
                    D22a — Kerangka Web & Klien API
                  </span>
                  <Badge variant="default" className="text-[10px]">
                    Selesai (Fokus Saat Ini)
                  </Badge>
                </div>
                <p className="mt-1 text-[11px] text-blue-800">
                  Fondasi React, TypeScript, Vite, Tailwind, shadcn/ui, Recharts, kontrak tipe data, dan klien HTTP loopback.
                </p>
              </div>

              <div className="rounded border border-slate-200 bg-slate-50 p-3 opacity-75">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-700">
                    D22b — Unggah & Profil Dataset
                  </span>
                  <Badge variant="outline" className="text-[10px]">
                    Tahap Selanjutnya
                  </Badge>
                </div>
                <p className="mt-1 text-[11px] text-slate-500">
                  Pratinjau struktur kolom, seleksi target, deteksi duplikasi, dan ringkasan distribusi data latihan.
                </p>
              </div>

              <div className="rounded border border-slate-200 bg-slate-50 p-3 opacity-75">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-700">
                    D23 — Konfigurasi & Monitor Pekerjaan
                  </span>
                  <Badge variant="outline" className="text-[10px]">
                    Mendatang
                  </Badge>
                </div>
                <p className="mt-1 text-[11px] text-slate-500">
                  Pemilihan metrik acuan dan pemantauan berkala kemajuan antrean evaluasi.
                </p>
              </div>
            </CardContent>
          </Card>
        </div>

        <Card>
          <CardHeader>
            <div className="flex items-center space-x-2">
              <Server className="h-5 w-5 text-slate-600" />
              <CardTitle className="text-base">
                Verifikasi Pustaka Grafik (Recharts)
              </CardTitle>
            </div>
            <CardDescription>
              Skema ilustratif struktur visualisasi kurva (komponen antarmuka percontohan, bukan data terukur)
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-48 w-full">
              <ResponsiveContainer>
                <LineChart data={ILLUSTRATIVE_CHART_DATA}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="tahap" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Line
                    type="monotone"
                    dataKey="nilai"
                    stroke="#2563eb"
                    strokeWidth={2}
                    dot={{ r: 3 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-2 text-center text-[11px] text-slate-400">
              Contoh diagram membuktikan bahwa Recharts terpasang dan berfungsi tanpa kegagalan kompilasi.
            </p>
          </CardContent>
        </Card>
      </main>
    </div>
  );
}
