import React, { useState, useEffect } from "react";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Cpu,
  FileSpreadsheet,
  Key,
  Layers,
  ShieldAlert,
  Sliders,
  Table,
} from "lucide-react";
import { createApiClient, ApiError } from "./lib/api";
import type {
  ConfigurationInput,
  ConfigurationResponse,
  DatasetResponse,
  FeatureType,
  HealthResponse,
  TaskType,
} from "./lib/types";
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

export function isValidLoopbackUrl(urlString: string): boolean {
  try {
    const url = new URL(urlString);
    if (url.protocol !== "http:" && url.protocol !== "https:") {
      return false;
    }
    const hostname = url.hostname.toLowerCase();
    if (hostname !== "localhost" && hostname !== "127.0.0.1") {
      return false;
    }
    if (url.username || url.password) {
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

export function App(): React.JSX.Element {
  // Sesi & Koneksi (In-memory state only; never stored in localStorage / sessionStorage)
  const [token, setToken] = useState<string>(() => {
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      return params.get("token") || "";
    }
    return "";
  });
  const [baseUrl, setBaseUrl] = useState<string>(() => {
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      return params.get("api") || "http://127.0.0.1:8765";
    }
    return "http://127.0.0.1:8765";
  });
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(false);
  const [healthError, setHealthError] = useState<string | null>(null);

  // Secure URL: scrub ?api= and ?token= parameters after reading into memory
  useEffect(() => {
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      const apiParam = params.get("api");
      if (apiParam && !isValidLoopbackUrl(apiParam)) {
        setHealthError(
          "API server address must use a valid loopback (http://localhost or http://127.0.0.1).",
        );
      }
      if (params.has("api") || params.has("token")) {
        const cleanUrl = window.location.pathname;
        window.history.replaceState({}, document.title, cleanUrl);
      }
    }
  }, []);

  // Upload Dataset State
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dataset, setDataset] = useState<DatasetResponse | null>(null);

  // Configuration Dataset State
  const [task, setTask] = useState<TaskType>("regression");
  const [target, setTarget] = useState<string>("");
  const [positiveLabel, setPositiveLabel] = useState<string>("");
  const [featureSelection, setFeatureSelection] = useState<
    Record<string, { included: boolean; dtype: FeatureType }>
  >({});
  const [acknowledgeDuplicates, setAcknowledgeDuplicates] =
    useState<boolean>(false);
  const [configuring, setConfiguring] = useState<boolean>(false);
  const [configError, setConfigError] = useState<string | null>(null);
  const [duplicateWarning, setDuplicateWarning] = useState<boolean>(false);
  const [configuration, setConfiguration] =
    useState<ConfigurationResponse | null>(null);

  // Initialize configuration when a new dataset is uploaded
  useEffect(() => {
    if (dataset && dataset.columns.length > 0) {
      const defaultTarget = dataset.columns[dataset.columns.length - 1];
      setTarget(defaultTarget);
      const initialFeatures: Record<
        string,
        { included: boolean; dtype: FeatureType }
      > = {};
      for (const col of dataset.columns) {
        if (col !== defaultTarget) {
          initialFeatures[col] = { included: true, dtype: "numeric" };
        }
      }
      setFeatureSelection(initialFeatures);
      setConfiguration(null);
      setConfigError(null);
      setDuplicateWarning(false);
      setAcknowledgeDuplicates(false);
    }
  }, [dataset]);

  // Update feature list when target changes
  const handleTargetChange = (newTarget: string) => {
    setTarget(newTarget);
    if (dataset) {
      const updated: Record<
        string,
        { included: boolean; dtype: FeatureType }
      > = {};
      for (const col of dataset.columns) {
        if (col !== newTarget) {
          updated[col] = featureSelection[col] || {
            included: true,
            dtype: "numeric",
          };
        }
      }
      setFeatureSelection(updated);
    }
  };

  const getClient = () => {
    if (!isValidLoopbackUrl(baseUrl)) {
      throw new Error(
        "API server address must use a valid loopback (http://localhost or http://127.0.0.1).",
      );
    }
    return createApiClient({
      baseUrl,
      getToken: () => token.trim(),
    });
  };

  const checkHealth = async () => {
    if (!isValidLoopbackUrl(baseUrl)) {
      setHealthError(
        "API server address must use a valid loopback (http://localhost or http://127.0.0.1).",
      );
      setHealth(null);
      return;
    }

    if (!token.trim()) {
      setHealthError("Session token is required to access backend endpoints.");
      setHealth(null);
      return;
    }

    setHealthLoading(true);
    setHealthError(null);

    try {
      const client = getClient();
      const data = await client.getHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      if (err instanceof ApiError) {
        setHealthError(`Error ${err.status} (${err.code}): ${err.message}`);
      } else if (err instanceof Error) {
        setHealthError(err.message);
      } else {
        setHealthError("Failed to reach loopback server.");
      }
    } finally {
      setHealthLoading(false);
    }
  };

  const handleUpload = async () => {
    if (!isValidLoopbackUrl(baseUrl)) {
      setUploadError(
        "API server address must use a valid loopback (http://localhost or http://127.0.0.1).",
      );
      return;
    }
    if (!selectedFile) {
      setUploadError("Select a CSV file first.");
      return;
    }
    if (!token.trim()) {
      setUploadError("Enter session token before uploading.");
      return;
    }

    setUploading(true);
    setUploadError(null);

    try {
      const client = getClient();
      const res = await client.uploadDataset(selectedFile);
      setDataset(res);
    } catch (err) {
      setDataset(null);
      if (err instanceof ApiError) {
        setUploadError(`Error ${err.status} (${err.code}): ${err.message}`);
      } else if (err instanceof Error) {
        setUploadError(err.message);
      } else {
        setUploadError("Failed to upload CSV file.");
      }
    } finally {
      setUploading(false);
    }
  };

  const handleSubmitConfiguration = async () => {
    if (!isValidLoopbackUrl(baseUrl)) {
      setConfigError(
        "API server address must use a valid loopback (http://localhost or http://127.0.0.1).",
      );
      return;
    }
    if (!dataset) {
      setConfigError("Upload a dataset before creating a configuration.");
      return;
    }
    if (!target) {
      setConfigError("Select a target column.");
      return;
    }

    const selectedFeatures = Object.entries(featureSelection)
      .filter(([col, conf]) => col !== target && conf.included)
      .map(([col, conf]) => ({ name: col, dtype: conf.dtype }));

    if (selectedFeatures.length === 0) {
      setConfigError("Select at least one feature column.");
      return;
    }

    const input: ConfigurationInput = {
      task,
      target,
      features: selectedFeatures,
      positive_label:
        task === "binary_classification"
          ? positiveLabel.trim() || null
          : null,
      acknowledge_duplicates: acknowledgeDuplicates,
      split_seed: 42,
    };

    setConfiguring(true);
    setConfigError(null);

    try {
      const client = getClient();
      const res = await client.createConfiguration(dataset.dataset_id, input);
      setConfiguration(res);
      setDuplicateWarning(false);
    } catch (err) {
      setConfiguration(null);
      if (err instanceof ApiError) {
        if (err.code === "duplicate_acknowledgement_required") {
          setDuplicateWarning(true);
        }
        setConfigError(`Error ${err.status} (${err.code}): ${err.message}`);
      } else if (err instanceof Error) {
        setConfigError(err.message);
      } else {
        setConfigError("Failed to configure dataset.");
      }
    } finally {
      setConfiguring(false);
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
                Local CPU Model Evaluation & Cross-Validation
              </p>
            </div>
          </div>
          <div className="flex items-center space-x-2">
            <Badge variant="outline" className="bg-slate-100 text-slate-700">
              Local CPU
            </Badge>
            <Badge
              variant="outline"
              className="bg-amber-50 text-amber-800 border-amber-300"
            >
              Provisional Limits
            </Badge>
            <Badge variant="secondary">D22b Active</Badge>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-6 py-8">
        <Alert variant="warning">
          <ShieldAlert className="h-4 w-4" />
          <AlertTitle className="font-semibold">
            Environment Principles & Project Limitations
          </AlertTitle>
          <AlertDescription className="mt-1 text-xs leading-relaxed text-amber-950">
            This application operates purely locally on the operator's CPU without
            cloud dependencies or paid third-party services. Resource allocation
            configurations are provisional and not measured as capacity guarantees.
            The integrity protocol strictly prohibits holdout data leakage to the user interface.
          </AlertDescription>
        </Alert>

        {/* 1. Session & Connection */}
        <Card>
          <CardHeader>
            <div className="flex items-center space-x-2">
              <Key className="h-5 w-5 text-blue-600" />
              <CardTitle className="text-lg">Local Session Configuration</CardTitle>
            </div>
            <CardDescription>
              Connect the interface to the local loopback backend using a session token
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid gap-4 md:grid-cols-2">
              <div className="space-y-2">
                <label
                  htmlFor="base-url-input"
                  className="text-xs font-semibold text-slate-700"
                >
                  API Server Address (Loopback)
                </label>
                <Input
                  id="base-url-input"
                  value={baseUrl}
                  onChange={(e) => setBaseUrl(e.target.value)}
                  placeholder="http://127.0.0.1:8765"
                  className="font-mono text-xs"
                />
              </div>

              <div className="space-y-2">
                <label
                  htmlFor="token-input"
                  className="text-xs font-semibold text-slate-700"
                >
                  Session Token (X-ModelArena-Token)
                </label>
                <Input
                  id="token-input"
                  type="password"
                  value={token}
                  onChange={(e) => setToken(e.target.value)}
                  placeholder="Copy secret token from API terminal log"
                  className="font-mono text-xs"
                />
              </div>
            </div>

            {healthError && (
              <Alert variant="destructive" id="connection-error">
                <AlertCircle className="h-4 w-4" />
                <AlertTitle>Connection Failed</AlertTitle>
                <AlertDescription className="text-xs">
                  {healthError}
                </AlertDescription>
              </Alert>
            )}

            {health && (
              <div className="rounded-md border bg-slate-50 p-3 space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-slate-600">API Version:</span>
                  <span className="font-semibold text-slate-900">
                    {health.api_version}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-600">Storage Status:</span>
                  <span className="inline-flex items-center text-emerald-700 font-medium">
                    <CheckCircle2 className="mr-1 h-3.5 w-3.5" />
                    {health.storage}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-600">Worker Supervisor Status:</span>
                  <Badge
                    variant={
                      health.worker === "available" ? "default" : "secondary"
                    }
                  >
                    {health.worker}
                  </Badge>
                </div>
              </div>
            )}
          </CardContent>
          <CardFooter>
            <Button
              id="check-health-button"
              onClick={checkHealth}
              disabled={healthLoading}
              variant="outline"
              size="sm"
            >
              <Activity className="mr-2 h-4 w-4" />
              {healthLoading ? "Checking..." : "Check Service Status"}
            </Button>
          </CardFooter>
        </Card>

        {/* 2. Upload Dataset */}
        <Card>
          <CardHeader>
            <div className="flex items-center space-x-2">
              <FileSpreadsheet className="h-5 w-5 text-blue-600" />
              <CardTitle className="text-lg">1. Upload CSV Dataset</CardTitle>
            </div>
            <CardDescription>
              Send CSV file to backend for boundary validation and private identity digest creation
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <label
                htmlFor="dataset-file-input"
                className="text-xs font-semibold text-slate-700"
              >
                Select CSV File
              </label>
              <Input
                id="dataset-file-input"
                type="file"
                accept=".csv,text/csv"
                onChange={(e) => {
                  const file = e.target.files?.[0] || null;
                  setSelectedFile(file);
                }}
              />
              <p className="text-[11px] text-slate-500">
                Local CSV format. Browser does not load row contents into interface memory.
              </p>
            </div>

            {uploadError && (
              <Alert variant="destructive" id="upload-error">
                <AlertCircle className="h-4 w-4" />
                <AlertTitle>Failed to Upload Dataset</AlertTitle>
                <AlertDescription className="text-xs">
                  {uploadError}
                </AlertDescription>
              </Alert>
            )}
          </CardContent>
          <CardFooter>
            <Button
              id="upload-button"
              onClick={handleUpload}
              disabled={uploading || !selectedFile}
            >
              {uploading ? "Uploading..." : "Upload CSV"}
            </Button>
          </CardFooter>
        </Card>

        {/* 3. Structural Preview (Server Response ONLY) */}
        {dataset && (
          <Card id="structural-preview-card">
            <CardHeader>
              <div className="flex items-center space-x-2">
                <Table className="h-5 w-5 text-indigo-600" />
                <CardTitle className="text-lg">
                  2. Dataset Structural Preview (Server Response)
                </CardTitle>
              </div>
              <CardDescription>
                Server validation metadata without browser reading row contents
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid gap-3 sm:grid-cols-3">
                <div className="rounded border bg-white p-3">
                  <div className="text-[11px] text-slate-500">Dataset ID</div>
                  <div
                    id="dataset-id"
                    className="truncate font-mono text-xs font-semibold text-slate-800"
                  >
                    {dataset.dataset_id}
                  </div>
                </div>
                <div className="rounded border bg-white p-3">
                  <div className="text-[11px] text-slate-500">Row Count</div>
                  <div
                    id="dataset-row-count"
                    className="text-base font-bold text-slate-900"
                  >
                    {dataset.row_count} rows
                  </div>
                </div>
                <div className="rounded border bg-white p-3">
                  <div className="text-[11px] text-slate-500">File Size</div>
                  <div
                    id="dataset-byte-count"
                    className="text-base font-bold text-slate-900"
                  >
                    {dataset.byte_count} bytes
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-xs font-semibold text-slate-700">
                  Detected Columns ({dataset.columns.length})
                </div>
                <div
                  id="dataset-columns-list"
                  className="flex flex-wrap gap-1.5"
                >
                  {dataset.columns.map((col) => (
                    <Badge
                      key={col}
                      data-column={col}
                      variant="outline"
                      className="bg-slate-100 font-mono text-xs"
                    >
                      {col}
                    </Badge>
                  ))}
                </div>
              </div>

              <div className="text-[11px] text-slate-500">
                Canonical SHA-256:{" "}
                <span id="dataset-canonical-hash" className="font-mono">
                  {dataset.canonical_sha256}
                </span>
              </div>
            </CardContent>
          </Card>
        )}

        {/* 4. Dataset Configuration Form */}
        {dataset && (
          <Card id="configuration-form-card">
            <CardHeader>
              <div className="flex items-center space-x-2">
                <Sliders className="h-5 w-5 text-indigo-600" />
                <CardTitle className="text-lg">
                  3. Evaluation & Feature Configuration
                </CardTitle>
              </div>
              <CardDescription>
                Select task type, target column, feature types, and confirm observation handling
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="space-y-2">
                  <label
                    htmlFor="target-select"
                    className="text-xs font-semibold text-slate-700"
                  >
                    Target Column
                  </label>
                  <select
                    id="target-select"
                    value={target}
                    onChange={(e) => handleTargetChange(e.target.value)}
                    className="flex h-10 w-full rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                  >
                    {dataset.columns.map((col) => (
                      <option key={col} value={col}>
                        {col}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="space-y-2">
                  <label
                    htmlFor="task-select"
                    className="text-xs font-semibold text-slate-700"
                  >
                    Task Type
                  </label>
                  <select
                    id="task-select"
                    value={task}
                    onChange={(e) => setTask(e.target.value as TaskType)}
                    className="flex h-10 w-full rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                  >
                    <option value="regression">Regression (regression)</option>
                    <option value="binary_classification">
                      Binary Classification (binary_classification)
                    </option>
                  </select>
                </div>
              </div>

              {task === "binary_classification" && (
                <div className="space-y-2">
                  <label
                    htmlFor="positive-label-input"
                    className="text-xs font-semibold text-slate-700"
                  >
                    Target Positive Label
                  </label>
                  <Input
                    id="positive-label-input"
                    value={positiveLabel}
                    onChange={(e) => setPositiveLabel(e.target.value)}
                    placeholder="Enter positive class value representation (e.g. 1, true, yes)"
                    className="text-xs"
                  />
                  <p className="text-[11px] text-slate-500">
                    Required for binary classification tasks for accurate metric calculation.
                  </p>
                </div>
              )}

              {/* Feature Selection */}
              <div className="space-y-3">
                <div className="text-xs font-semibold text-slate-700">
                  Feature Selection and Data Types
                </div>
                <div
                  id="features-selection-list"
                  className="space-y-2 rounded-md border bg-slate-50/50 p-3"
                >
                  {dataset.columns
                    .filter((col) => col !== target)
                    .map((col) => {
                      const conf = featureSelection[col] || {
                        included: true,
                        dtype: "numeric",
                      };
                      return (
                        <div
                          key={col}
                          className="flex items-center justify-between rounded bg-white p-2 border"
                        >
                          <div className="flex items-center space-x-2">
                            <input
                              type="checkbox"
                              id={`feature-check-${col}`}
                              checked={conf.included}
                              onChange={(e) => {
                                setFeatureSelection((prev) => ({
                                  ...prev,
                                  [col]: {
                                    ...conf,
                                    included: e.target.checked,
                                  },
                                }));
                              }}
                              className="h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                            />
                            <label
                              htmlFor={`feature-check-${col}`}
                              className="text-xs font-medium text-slate-800"
                            >
                              {col}
                            </label>
                          </div>

                          <div className="flex items-center space-x-2">
                            <label
                              htmlFor={`feature-dtype-${col}`}
                              className="text-[11px] text-slate-500"
                            >
                              Type:
                            </label>
                            <select
                              id={`feature-dtype-${col}`}
                              value={conf.dtype}
                              disabled={!conf.included}
                              onChange={(e) => {
                                setFeatureSelection((prev) => ({
                                  ...prev,
                                  [col]: {
                                    ...conf,
                                    dtype: e.target.value as FeatureType,
                                  },
                                }));
                              }}
                              className="h-8 rounded border border-input bg-background px-2 text-xs"
                            >
                              <option value="numeric">numeric</option>
                              <option value="categorical">categorical</option>
                              <option value="boolean">boolean</option>
                            </select>
                          </div>
                        </div>
                      );
                    })}
                </div>
              </div>

              {/* Duplicate Risk Acknowledgement */}
              <div className="space-y-3 pt-2">
                <div className="flex items-start space-x-3 rounded-md border border-amber-200 bg-amber-50/40 p-3">
                  <input
                    type="checkbox"
                    id="acknowledge-duplicates-checkbox"
                    checked={acknowledgeDuplicates}
                    onChange={(e) => setAcknowledgeDuplicates(e.target.checked)}
                    className="mt-0.5 h-4 w-4 rounded border-amber-400 text-amber-600 focus:ring-amber-500"
                  />
                  <div className="space-y-1">
                    <label
                      htmlFor="acknowledge-duplicates-checkbox"
                      className="text-xs font-medium text-amber-950 cursor-pointer"
                    >
                      I understand and acknowledge the risk of duplicate data/repeated observations.
                    </label>
                    <p className="text-[11px] text-amber-900 leading-relaxed">
                      Random splitting assumes observations are independent.
                      The presence of rows with identical features (even with differing targets) can
                      make evaluation estimates appear overly optimistic. Rows are preserved.
                    </p>
                  </div>
                </div>

                {duplicateWarning && (
                  <Alert variant="warning" id="duplicate-warning-alert">
                    <AlertCircle className="h-4 w-4" />
                    <AlertTitle>Duplicate Risk Warning Detected</AlertTitle>
                    <AlertDescription className="text-xs">
                      Server rejected the configuration due to detected rows with repeated features
                      (or differing targets) that have not been explicitly acknowledged. Check the
                      risk acknowledgement box above before resubmitting.
                    </AlertDescription>
                  </Alert>
                )}
              </div>

              {configError && !duplicateWarning && (
                <Alert variant="destructive" id="config-error">
                  <AlertCircle className="h-4 w-4" />
                  <AlertTitle>Failed to Create Configuration</AlertTitle>
                  <AlertDescription className="text-xs">
                    {configError}
                  </AlertDescription>
                </Alert>
              )}
            </CardContent>
            <CardFooter>
              <Button
                id="submit-config-button"
                onClick={handleSubmitConfiguration}
                disabled={configuring}
              >
                {configuring ? "Processing..." : "Submit Configuration"}
              </Button>
            </CardFooter>
          </Card>
        )}

        {/* 5. Training-Only Data Profile Display */}
        {configuration && (
          <Card id="training-profile-card">
            <CardHeader>
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-2">
                  <Layers className="h-5 w-5 text-emerald-600" />
                  <CardTitle className="text-lg">
                    4. Training Partition Data Profile
                  </CardTitle>
                </div>
                <Badge
                  id="partition-badge"
                  className="bg-emerald-600 font-mono text-xs"
                >
                  Partition: {configuration.profile.partition}
                </Badge>
              </div>
              <CardDescription>
                Statistical analysis from isolated training data only. Holdout data is locked.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
              <div className="grid gap-3 sm:grid-cols-3">
                <div className="rounded border bg-white p-3">
                  <div className="text-[11px] text-slate-500">
                    Training Row Count
                  </div>
                  <div
                    id="profile-row-count"
                    className="text-base font-bold text-slate-900"
                  >
                    {configuration.profile.row_count} rows
                  </div>
                </div>

                <div className="rounded border bg-white p-3">
                  <div className="text-[11px] text-slate-500">Active Features</div>
                  <div
                    id="profile-feature-count"
                    className="text-base font-bold text-slate-900"
                  >
                    {configuration.profile.feature_count} features
                  </div>
                </div>

                <div className="rounded border bg-white p-3">
                  <div className="text-[11px] text-slate-500">Holdout Lock Status</div>
                  <div
                    id="holdout-lock-status"
                    className="text-sm font-semibold text-slate-800"
                  >
                    {configuration.holdout_lock || "available (isolated)"}
                  </div>
                </div>
              </div>

              {/* Duplicate Data Details */}
              <div className="rounded-md border p-3 bg-slate-50">
                <div className="text-xs font-bold text-slate-800 mb-2">
                  Duplicate Detection Report (Repeated Observations)
                </div>
                <div className="grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-3">
                  <div>
                    <span className="text-slate-500">Repeated Feature Groups: </span>
                    <span id="dup-feature-groups" className="font-semibold">
                      {configuration.profile.duplicates.feature_groups}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">Extra Feature Rows: </span>
                    <span id="dup-feature-extra" className="font-semibold">
                      {configuration.profile.duplicates.feature_extra_rows}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">Full Row Groups: </span>
                    <span id="dup-full-groups" className="font-semibold">
                      {configuration.profile.duplicates.full_row_groups}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">Extra Full Rows: </span>
                    <span id="dup-full-extra" className="font-semibold">
                      {configuration.profile.duplicates.full_row_extra_rows}
                    </span>
                  </div>
                  <div className="sm:col-span-2">
                    <span className="text-slate-500">
                      Similar Feature Groups with Differing Targets:{" "}
                    </span>
                    <span
                      id="dup-conflicting"
                      className="font-bold text-amber-700"
                    >
                      {configuration.profile.duplicates.conflicting_label_groups}
                    </span>
                  </div>
                </div>
              </div>

              {/* Feature Profiles */}
              <div className="space-y-2">
                <div className="text-xs font-semibold text-slate-700">
                  Training Feature Profile Details
                </div>
                <div className="space-y-2">
                  {configuration.profile.features.map((feat) => (
                    <div
                      key={feat.name}
                      className="rounded border bg-white p-3 text-xs space-y-1"
                    >
                      <div className="flex items-center justify-between font-medium">
                        <span className="font-mono text-slate-800">
                          {feat.name}
                        </span>
                        <Badge variant="outline" className="text-[10px]">
                          {feat.dtype}
                        </Badge>
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-slate-600 text-[11px] pt-1">
                        <div>Unique Values: {feat.distinct_count}</div>
                        <div>Missing Values: {feat.missing_count}</div>
                        {feat.numeric && (
                          <>
                            <div>
                              Mean:{" "}
                              {feat.numeric.mean !== null
                                ? feat.numeric.mean.toFixed(2)
                                : "-"}
                            </div>
                            <div>
                              Range: {feat.numeric.minimum} -{" "}
                              {feat.numeric.maximum}
                            </div>
                          </>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Profile Warnings */}
              {configuration.profile.warnings.length > 0 && (
                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-700">
                    Dataset Characteristic Warnings ({configuration.profile.warnings.length})
                  </div>
                  <div className="space-y-1.5">
                    {configuration.profile.warnings.map((warn, idx) => (
                      <div
                        key={idx}
                        className="rounded border border-amber-200 bg-amber-50/50 p-2 text-xs text-amber-900"
                      >
                        <span className="font-mono font-semibold">
                          [{warn.code}]
                        </span>{" "}
                        {warn.message}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Holdout Isolation Guarantee */}
              <div
                id="holdout-protection-note"
                className="rounded-md border border-slate-200 bg-slate-100/70 p-3 text-xs text-slate-600 leading-relaxed"
              >
                <strong>Holdout Protection Note:</strong> Final evaluation (holdout)
                data is completely isolated on the backend server and is never loaded or
                previewed in this browser. Only training partition data is analyzed
                in the profile table above.
              </div>
            </CardContent>
          </Card>
        )}
      </main>
    </div>
  );
}
