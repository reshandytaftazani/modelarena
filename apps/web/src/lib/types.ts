/**
 * Typed contracts matching ModelArena FastAPI backend models exactly.
 * References: apps/api/main.py, ml/contracts.py, apps/api/services/leaderboard.py
 */

export type TaskType = "binary_classification" | "regression";

export type FeatureType = "numeric" | "categorical" | "boolean";

export interface HealthResponse {
  api_version: "v1";
  storage: "available";
  worker: "available" | "not_detected" | "unknown";
}

export interface DatasetResponse {
  dataset_id: string;
  raw_sha256: string;
  canonical_sha256: string;
  columns: string[];
  row_count: number;
  byte_count: number;
}

export interface DeletionResponse {
  dataset_id: string;
  state: "deletion_pending" | "deleted";
  file_cleanup_failed: boolean;
  disclosure: string;
}

export interface DeletionDisclosure {
  dataset_id: string;
  linked_experiments: number;
  active_jobs: number;
  deletion_pending: boolean;
  confirmed_deletion_supported: boolean;
  disclosure: string;
}

export interface FeatureInput {
  name: string;
  dtype: FeatureType;
}

export interface ConfigurationInput {
  task: TaskType;
  target: string;
  features: FeatureInput[];
  positive_label?: string | null;
  acknowledge_duplicates: boolean;
  split_seed: number;
}

export interface NumericSummary {
  count: number;
  mean: number | null;
  std: number | null;
  minimum: number | null;
  maximum: number | null;
  quantiles: [number, number][];
}

export interface FeatureProfile {
  name: string;
  dtype: FeatureType;
  missing_count: number;
  missing_fraction: number;
  distinct_count: number;
  numeric: NumericSummary | null;
  top_counts: [string | boolean, number][];
}

export interface TargetProfile {
  task: TaskType;
  class_counts: [number, number][];
  minority_ratio: number | null;
  numeric: NumericSummary | null;
}

export interface DuplicateCounts {
  feature_groups: number;
  feature_extra_rows: number;
  full_row_groups: number;
  full_row_extra_rows: number;
  conflicting_label_groups: number;
}

export interface ProfileWarning {
  code: string;
  message: string;
  feature?: string | null;
  heuristic: boolean;
}

export interface DatasetProfile {
  partition: string;
  row_count: number;
  feature_count: number;
  features: FeatureProfile[];
  target: TargetProfile;
  duplicates: DuplicateCounts;
  warnings: ProfileWarning[];
  warnings_truncated: boolean;
}

export interface ConfigurationResponse {
  configuration_id: string;
  profile: DatasetProfile;
  holdout_lock: "reserved" | "consumed" | null;
}

export interface ExperimentInput {
  configuration_id: string;
  primary_metric?: string | null;
  model_seed: number;
}

export interface ExperimentResponse {
  experiment_id: string;
}

export interface QueueInput {
  idempotency_key: string;
}

export interface WorkProgress {
  family: string;
  fold_index: number;
  finished_units: number;
  total_units: number;
}

export interface JobResponse {
  job_id: string;
  experiment_id: string;
  kind: string;
  state: string;
  cancel_requested: boolean;
  stage: string;
  created_at: string;
  updated_at: string;
  heartbeat_at: string | null;
  safe_error: string | null;
  progress?: WorkProgress | null;
}

export interface LeaderboardEntry {
  candidate_id: string;
  family: string;
  mean: number | null;
  std: number | null;
  mean_fit_seconds: number | null;
  baseline_delta: number | null;
  tied: boolean;
}

export interface Leaderboard {
  experiment_id: string;
  job_id: string | null;
  primary_metric: string;
  direction: string;
  ranked: LeaderboardEntry[];
  unranked: LeaderboardEntry[];
  partition: string;
}

export type ExplanationSeverity = "info" | "warning" | "positive";

export interface ExplanationSection {
  key: string;
  title: string;
  severity: ExplanationSeverity;
  summary: string;
  details: string[];
}

export interface ExperimentExplanation {
  schema_version: number;
  experiment_id: string;
  job_id: string | null;
  task: TaskType;
  primary_metric: string;
  direction: "maximize" | "minimize";
  engine: "rule_based" | "local_llm";
  fallback_used: boolean;
  fallback_reason: string | null;
  partition_scope: "cross_validation_training" | "cross_validation_and_holdout";
  holdout_disclosed: boolean;
  headline: string;
  sections: ExplanationSection[];
  llm_narrative?: string | null;
}

export interface MetricValue {
  name: string;
  value: number | null;
  reason?: string | null;
}

export interface MetricBundle {
  task: TaskType;
  sample_count: number;
  metrics: MetricValue[];
  confusion_matrix?: [[number, number], [number, number]] | null;
}

export interface EpochLoss {
  epoch: number;
  train_loss: number;
  val_loss: number | null;
}

export interface FoldResult {
  fold_index: number;
  validation_row_ids: number[];
  status: string;
  metrics: MetricBundle | null;
  fit_seconds: number;
  score_seconds: number;
  error: string | null;
  best_epoch: number | null;
  epochs_trained: number | null;
  stop_reason: string | null;
  inner_fit_row_count?: number | null;
  loss_curve?: EpochLoss[] | null;
}

export interface MetricSummary {
  name: string;
  mean: number | null;
  std: number | null;
  valid_folds: number;
  reason: string | null;
}

export interface RunConfig {
  schema_version: number;
  split_seed: number;
  model_seed: number;
  family: string;
  primary_metric: string | null;
}

export interface DiagnosticPoint {
  row_id: number;
  fold_index: number;
  truth: number;
  prediction: number;
  probability?: number | null;
  residual?: number | null;
}

export interface FeatureImportanceItem {
  feature: string;
  mean: number;
  std: number;
}

export interface PermutationImportance {
  partition: string;
  metric: string;
  direction: "maximize" | "minimize";
  repeats: number;
  seed: number;
  features: FeatureImportanceItem[];
}

export interface OofDiagnostics {
  partition: string;
  sample_count: number;
  points: DiagnosticPoint[];
  metrics: MetricBundle;
  roc_curve: [number, number][];
  pr_curve: [number, number][];
  permutation_importance?: PermutationImportance | null;
}

export interface CandidateResponse {
  candidate_id: string;
  candidate_digest: string | null;
  task: TaskType;
  family: string;
  model_seed: number;
  split_sha256: string;
  primary_metric: string;
  direction: "maximize" | "minimize";
  expected_fold_indices: number[];
  folds: FoldResult[];
  summary: MetricSummary[];
  total_seconds: number;
  run_config: RunConfig | null;
  diagnostics: OofDiagnostics | null;
  eligible: boolean;
  config_sha256?: string | null;
}

export interface FinalResultPayload {
  finalization_id: string;
  scope_id: string;
  experiment_id: string;
  candidate_id: string;
  candidate_digest: string;
  task: TaskType;
  primary_metric: string;
  primary_score: number;
  evaluation_seconds: number;
  evaluated_at: string;
  metrics: MetricBundle;
  epoch_budget?: number | null;
  evidence_sha256?: string | null;
  regression_residuals?: [number, number][] | null;
}

export interface FinalizationInput {
  candidate_id: string;
  expected_digest: string;
  acknowledge: boolean;
  idempotency_key?: string | null;
}

export interface FinalizationResponse {
  finalization_id: string;
  scope_id: string;
  experiment_id: string;
  candidate_id: string;
  candidate_digest: string;
  state: string;
  primary_metric: string;
  primary_score: number;
  direction: string;
  created_at: string;
  job_id?: string | null;
  result?: FinalResultPayload | null;
}

export interface FinalizationAuditEntry {
  occurred_at: string;
  actor: string;
  event: string;
}

export interface FinalizationStatusResponse {
  scope_id: string;
  state: string;
  finalization_id?: string | null;
  experiment_id?: string | null;
  candidate_id?: string | null;
  candidate_digest?: string | null;
  job_id?: string | null;
  evaluation_started_at?: string | null;
  audit: FinalizationAuditEntry[];
  result?: FinalResultPayload | null;
}

export interface FinalizationRetryInput {
  idempotency_key: string;
}

export interface ApiErrorDetail {
  field?: string;
  code: string;
}

export interface ApiErrorEnvelope {
  error: {
    code: string;
    message: string;
    details: ApiErrorDetail[];
    request_id: string | null;
  };
}
