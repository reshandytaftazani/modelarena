/**
 * Real API client implementation for ModelArena.
 * Every endpoint maps directly to verified route definitions in apps/api/main.py.
 *
 * Endpoint proofs:
 * - GET /health                                            -> apps/api/main.py:314
 * - POST /api/v1/datasets                                  -> apps/api/main.py:318
 * - DELETE /api/v1/datasets/{dataset_id}                   -> apps/api/main.py:338
 * - GET /api/v1/datasets/{dataset_id}/deletion-disclosure  -> apps/api/main.py:345
 * - POST /api/v1/datasets/{dataset_id}/configurations      -> apps/api/main.py:349
 * - GET /api/v1/configurations/{configuration_id}/profile  -> apps/api/main.py:363
 * - POST /api/v1/experiments                               -> apps/api/main.py:367
 * - POST /api/v1/experiments/{experiment_id}/jobs         -> apps/api/main.py:379
 * - GET /api/v1/jobs/{job_id}                              -> apps/api/main.py:387
 * - POST /api/v1/jobs/{job_id}/cancel                     -> apps/api/main.py:391
 * - POST /api/v1/jobs/{job_id}/retry                      -> apps/api/main.py:403
 * - GET /api/v1/experiments/{experiment_id}/leaderboard   -> apps/api/main.py:411
 * - GET /api/v1/candidates/{candidate_id}                 -> apps/api/main.py:415
 * - POST /api/v1/experiments/{experiment_id}/finalization -> apps/api/main.py:420
 * - GET /api/v1/experiments/{experiment_id}/finalization  -> apps/api/main.py:457
 * - POST /api/v1/experiments/{experiment_id}/finalization/retry -> apps/api/main.py:461
 * - GET /api/v1/experiments/{experiment_id}/report        -> apps/api/main.py:470
 */

import type {
  ApiErrorDetail,
  ApiErrorEnvelope,
  CandidateResponse,
  ConfigurationInput,
  ConfigurationResponse,
  DatasetProfile,
  DatasetResponse,
  DeletionDisclosure,
  DeletionResponse,
  ExperimentExplanation,
  ExperimentInput,
  ExperimentResponse,
  FinalizationInput,
  FinalizationResponse,
  FinalizationStatusResponse,
  HealthResponse,
  JobResponse,
  Leaderboard,
} from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: ApiErrorDetail[];
  readonly requestId: string | null;

  constructor(
    status: number,
    code: string,
    message: string,
    details: ApiErrorDetail[] = [],
    requestId: string | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
  }
}

export interface ApiClientConfig {
  baseUrl?: string;
  getToken: () => string | null;
}

export class ModelArenaClient {
  private readonly baseUrl: string;
  private readonly getToken: () => string | null;

  constructor(config: ApiClientConfig) {
    this.baseUrl = config.baseUrl ? config.baseUrl.replace(/\/+$/, "") : "";
    this.getToken = config.getToken;
  }

  private async request<T>(
    path: string,
    options: RequestInit = {},
  ): Promise<T> {
    const token = this.getToken();
    const headers = new Headers(options.headers || {});

    if (token) {
      headers.set("X-ModelArena-Token", token);
    }

    const response = await fetch(`${this.baseUrl}${path}`, {
      ...options,
      headers,
    });

    const requestId = response.headers.get("X-Request-ID");

    if (!response.ok) {
      let code = "http_error";
      let message = `Request failed with status ${response.status}`;
      let details: ApiErrorDetail[] = [];

      try {
        const errorJson = (await response.json()) as ApiErrorEnvelope;
        if (errorJson && errorJson.error) {
          code = errorJson.error.code || code;
          message = errorJson.error.message || message;
          details = errorJson.error.details || [];
        }
      } catch {
        // Response body was not JSON
      }

      throw new ApiError(response.status, code, message, details, requestId);
    }

    if (response.status === 204) {
      return undefined as unknown as T;
    }

    return (await response.json()) as T;
  }

  // GET /health (apps/api/main.py:314)
  async getHealth(): Promise<HealthResponse> {
    return this.request<HealthResponse>("/health", {
      method: "GET",
    });
  }

  // POST /api/v1/datasets (apps/api/main.py:318)
  async uploadDataset(file: File): Promise<DatasetResponse> {
    const formData = new FormData();
    formData.append("file", file);

    return this.request<DatasetResponse>("/api/v1/datasets", {
      method: "POST",
      body: formData,
    });
  }

  // DELETE /api/v1/datasets/{dataset_id} (apps/api/main.py:338)
  async deleteDataset(
    datasetId: string,
    acknowledge: boolean,
  ): Promise<DeletionResponse> {
    return this.request<DeletionResponse>(`/api/v1/datasets/${datasetId}`, {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ acknowledge }),
    });
  }

  // GET /api/v1/datasets/{dataset_id}/deletion-disclosure (apps/api/main.py:345)
  async getDeletionDisclosure(datasetId: string): Promise<DeletionDisclosure> {
    return this.request<DeletionDisclosure>(
      `/api/v1/datasets/${datasetId}/deletion-disclosure`,
      {
        method: "GET",
      },
    );
  }

  // POST /api/v1/datasets/{dataset_id}/configurations (apps/api/main.py:349)
  async createConfiguration(
    datasetId: string,
    input: ConfigurationInput,
  ): Promise<ConfigurationResponse> {
    return this.request<ConfigurationResponse>(
      `/api/v1/datasets/${datasetId}/configurations`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(input),
      },
    );
  }

  // GET /api/v1/configurations/{configuration_id}/profile (apps/api/main.py:363)
  async getConfigurationProfile(
    configurationId: string,
  ): Promise<DatasetProfile> {
    return this.request<DatasetProfile>(
      `/api/v1/configurations/${configurationId}/profile`,
      {
        method: "GET",
      },
    );
  }

  // POST /api/v1/experiments (apps/api/main.py:367)
  async createExperiment(input: ExperimentInput): Promise<ExperimentResponse> {
    return this.request<ExperimentResponse>("/api/v1/experiments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    });
  }

  // POST /api/v1/experiments/{experiment_id}/jobs (apps/api/main.py:379)
  async enqueueJob(
    experimentId: string,
    idempotencyKey: string,
  ): Promise<JobResponse> {
    return this.request<JobResponse>(
      `/api/v1/experiments/${experimentId}/jobs`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ idempotency_key: idempotencyKey }),
      },
    );
  }

  // GET /api/v1/jobs/{job_id} (apps/api/main.py:387)
  async getJob(jobId: string): Promise<JobResponse> {
    return this.request<JobResponse>(`/api/v1/jobs/${jobId}`, {
      method: "GET",
    });
  }

  // POST /api/v1/jobs/{job_id}/cancel (apps/api/main.py:391)
  // Backend requires empty body; any body payload returns 422 unexpected_body.
  async cancelJob(jobId: string): Promise<JobResponse> {
    return this.request<JobResponse>(`/api/v1/jobs/${jobId}/cancel`, {
      method: "POST",
    });
  }

  // POST /api/v1/jobs/{job_id}/retry (apps/api/main.py:403)
  async retryJob(
    jobId: string,
    idempotencyKey: string,
  ): Promise<JobResponse> {
    return this.request<JobResponse>(`/api/v1/jobs/${jobId}/retry`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ idempotency_key: idempotencyKey }),
    });
  }

  // GET /api/v1/experiments/{experiment_id}/leaderboard (apps/api/main.py:411)
  async getLeaderboard(experimentId: string): Promise<Leaderboard> {
    return this.request<Leaderboard>(
      `/api/v1/experiments/${experimentId}/leaderboard`,
      {
        method: "GET",
      },
    );
  }

  // GET /api/v1/experiments/{experiment_id}/explanation
  async getExperimentExplanation(
    experimentId: string,
    useLocalLlm = false,
  ): Promise<ExperimentExplanation> {
    const query = useLocalLlm ? "?use_local_llm=true" : "";
    return this.request<ExperimentExplanation>(
      `/api/v1/experiments/${experimentId}/explanation${query}`,
      {
        method: "GET",
      },
    );
  }

  // GET /api/v1/candidates/{candidate_id} (apps/api/main.py:415)
  async getCandidate(candidateId: string): Promise<CandidateResponse> {
    return this.request<CandidateResponse>(
      `/api/v1/candidates/${candidateId}`,
      {
        method: "GET",
      },
    );
  }

  // POST /api/v1/experiments/{experiment_id}/finalization (apps/api/main.py:420)
  async reserveFinalization(
    experimentId: string,
    input: FinalizationInput,
  ): Promise<FinalizationResponse> {
    return this.request<FinalizationResponse>(
      `/api/v1/experiments/${experimentId}/finalization`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(input),
      },
    );
  }

  // GET /api/v1/experiments/{experiment_id}/finalization (apps/api/main.py:457)
  async getFinalizationStatus(
    experimentId: string,
  ): Promise<FinalizationStatusResponse> {
    return this.request<FinalizationStatusResponse>(
      `/api/v1/experiments/${experimentId}/finalization`,
      {
        method: "GET",
      },
    );
  }

  // POST /api/v1/experiments/{experiment_id}/finalization/retry (apps/api/main.py:461)
  async retryFinalization(
    experimentId: string,
    idempotencyKey: string,
  ): Promise<JobResponse> {
    return this.request<JobResponse>(
      `/api/v1/experiments/${experimentId}/finalization/retry`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ idempotency_key: idempotencyKey }),
      },
    );
  }

  // GET /api/v1/experiments/{experiment_id}/report (apps/api/main.py:470)
  async downloadReport(experimentId: string): Promise<Blob> {
    const token = this.getToken();
    const headers = new Headers();
    if (token) {
      headers.set("X-ModelArena-Token", token);
    }
    const response = await fetch(
      `${this.baseUrl}/api/v1/experiments/${experimentId}/report`,
      {
        method: "GET",
        headers,
      },
    );
    if (!response.ok) {
      let code = "download_failed";
      let message = `Report download failed with status ${response.status}`;
      let details: ApiErrorDetail[] = [];
      try {
        const errorJson = (await response.json()) as ApiErrorEnvelope;
        if (errorJson && errorJson.error) {
          code = errorJson.error.code || code;
          message = errorJson.error.message || message;
          details = errorJson.error.details || [];
        }
      } catch {
        // Non-JSON response body
      }
      const requestId = response.headers.get("X-Request-ID");
      throw new ApiError(response.status, code, message, details, requestId);
    }
    return response.blob();
  }
}

// Global factory helper
export function createApiClient(config: ApiClientConfig): ModelArenaClient {
  return new ModelArenaClient(config);
}
