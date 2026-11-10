import React, { useState, useEffect, useRef, useId } from "react";
import {
  Lock,
  ShieldCheck,
  AlertCircle,
  RefreshCw,
  CheckCircle2,
  Clock,
  RotateCcw,
  Layers,
  ChevronDown,
  ChevronUp,
} from "lucide-react";
import {
  Card,
  CardHeader,
  CardTitle,
  CardDescription,
  CardContent,
} from "../../components/ui/card";
import { Button } from "../../components/ui/button";
import { Badge } from "../../components/ui/badge";
import { Alert, AlertDescription, AlertTitle } from "../../components/ui/alert";
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
} from "recharts";
import { ModelArenaClient, ApiError } from "../../lib/api";
import type {
  CandidateResponse,
  FinalizationStatusResponse,
  FinalResultPayload,
  JobResponse,
  Leaderboard,
} from "../../lib/types";

interface FinalEvaluationProps {
  experimentId: string;
  leaderboard: Leaderboard;
  apiClient: ModelArenaClient;
  token: string;
  isOpen: boolean;
  onToggleOpen: () => void;
  onStatusChange?: (status: FinalizationStatusResponse | null) => void;
}

export const FinalEvaluation: React.FC<FinalEvaluationProps> = ({
  experimentId,
  leaderboard,
  apiClient,
  token,
  isOpen,
  onToggleOpen,
  onStatusChange,
}) => {
  // Candidate options state
  const [candidateCache, setCandidateCache] = useState<Record<string, CandidateResponse>>({});
  const [selectedCandidateId, setSelectedCandidateId] = useState<string>("");
  const [acknowledged, setAcknowledged] = useState<boolean>(false);

  // Finalization state
  const [status, setStatus] = useState<FinalizationStatusResponse | null>(null);
  const [statusLoading, setStatusLoading] = useState<boolean>(false);
  const [statusError, setStatusError] = useState<string | null>(null);

  // Job monitoring for finalization
  const [finalJob, setFinalJob] = useState<JobResponse | null>(null);

  // In-flight and retry refs
  const isSubmittingRef = useRef<boolean>(false);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const submissionKeyRef = useRef<string | null>(null);

  const isRetryingRef = useRef<boolean>(false);
  const [isRetrying, setIsRetrying] = useState<boolean>(false);
  const retryKeyRef = useRef<string | null>(null);

  // Polling & network tracking
  const [isDisconnected, setIsDisconnected] = useState<boolean>(false);
  const isPollingStatusRef = useRef<boolean>(false);
  const isPollingJobRef = useRef<boolean>(false);
  const generationRef = useRef<number>(0);

  const acknowledgeId = useId();

  // Reset or initialize generation on experiment / token change
  useEffect(() => {
    generationRef.current++;
    setStatus(null);
    setFinalJob(null);
    setSelectedCandidateId("");
    setAcknowledged(false);
    submissionKeyRef.current = null;
    retryKeyRef.current = null;
    setIsDisconnected(false);
    setStatusError(null);
  }, [experimentId, token]);

  // Fetch status whenever explicitly opened or reconnecting
  const fetchStatus = async () => {
    if (!isOpen || !experimentId || !token.trim()) return;
    const currentGen = generationRef.current;
    setStatusLoading(true);
    setStatusError(null);
    try {
      const res = await apiClient.getFinalizationStatus(experimentId);
      if (generationRef.current !== currentGen) return;
      setStatus(res);
      setIsDisconnected(false);
      onStatusChange?.(res);
      if (res.candidate_id && !candidateCache[res.candidate_id]) {
        try {
          const cand = await apiClient.getCandidate(res.candidate_id);
          if (generationRef.current === currentGen) {
            setCandidateCache((prev) => ({ ...prev, [cand.candidate_id]: cand }));
          }
        } catch {
          // Non-blocking
        }
      }
      if (res.job_id && !finalJob) {
        try {
          const j = await apiClient.getJob(res.job_id);
          if (generationRef.current === currentGen) {
            setFinalJob(j);
          }
        } catch {
          // Non-blocking
        }
      }
    } catch (err) {
      if (generationRef.current !== currentGen) return;
      if (err instanceof ApiError) {
        setStatusError(`Failed to fetch finalization status (${err.code}): ${err.message}`);
      } else if (err instanceof Error) {
        setStatusError(err.message);
      } else {
        setStatusError("An unknown error occurred while fetching finalization status.");
      }
    } finally {
      if (generationRef.current === currentGen) {
        setStatusLoading(false);
      }
    }
  };

  useEffect(() => {
    if (isOpen) {
      fetchStatus();
    }
  }, [isOpen, experimentId]);

  // Load candidate details for ranked candidates to evaluate eligibility and digest
  useEffect(() => {
    if (!isOpen || !leaderboard || !leaderboard.ranked || leaderboard.ranked.length === 0) return;
    const currentGen = generationRef.current;
    const missing = leaderboard.ranked.filter((r) => !candidateCache[r.candidate_id]);
    if (missing.length === 0) return;

    missing.forEach((r) => {
      apiClient
        .getCandidate(r.candidate_id)
        .then((cand) => {
          if (generationRef.current === currentGen) {
            setCandidateCache((prev) => ({ ...prev, [cand.candidate_id]: cand }));
          }
        })
        .catch(() => {
          // non-blocking
        });
    });
  }, [isOpen, leaderboard]);

  // Compute eligible candidates with non-null digest
  const eligibleCandidates = (leaderboard?.ranked || [])
    .map((r) => candidateCache[r.candidate_id])
    .filter(
      (c): c is CandidateResponse =>
        Boolean(c) &&
        c.eligible === true &&
        typeof c.candidate_digest === "string" &&
        c.candidate_digest.length === 64,
    );

  // Automatically select first eligible candidate if none selected
  useEffect(() => {
    if (
      status?.state === "unselected" &&
      !selectedCandidateId &&
      eligibleCandidates.length > 0
    ) {
      setSelectedCandidateId(eligibleCandidates[0].candidate_id);
    }
  }, [status?.state, selectedCandidateId, eligibleCandidates]);

  // Active work polling
  const isWorkActive =
    status !== null &&
    (status.state === "reserved" ||
      status.state === "refitting" ||
      status.state === "evaluating" ||
      (finalJob !== null &&
        (finalJob.state === "queued" || finalJob.state === "running")));

  useEffect(() => {
    if (!isOpen || !isWorkActive || isDisconnected) return;
    const currentGen = generationRef.current;

    const interval = setInterval(async () => {
      if (generationRef.current !== currentGen) return;

      // Poll status
      if (!isPollingStatusRef.current) {
        isPollingStatusRef.current = true;
        try {
          const res = await apiClient.getFinalizationStatus(experimentId);
          if (generationRef.current === currentGen) {
            setStatus(res);
            onStatusChange?.(res);
            if (res.job_id && (!finalJob || finalJob.job_id !== res.job_id)) {
              const j = await apiClient.getJob(res.job_id);
              if (generationRef.current === currentGen) {
                setFinalJob(j);
              }
            }
          }
        } catch {
          if (generationRef.current === currentGen) {
            setIsDisconnected(true);
          }
        } finally {
          isPollingStatusRef.current = false;
        }
      }

      // Poll job if active
      if (
        status?.job_id &&
        finalJob &&
        (finalJob.state === "queued" || finalJob.state === "running") &&
        !isPollingJobRef.current
      ) {
        isPollingJobRef.current = true;
        try {
          const j = await apiClient.getJob(status.job_id);
          if (generationRef.current === currentGen) {
            setFinalJob(j);
          }
        } catch {
          if (generationRef.current === currentGen) {
            setIsDisconnected(true);
          }
        } finally {
          isPollingJobRef.current = false;
        }
      }
    }, 1500);

    return () => clearInterval(interval);
  }, [isOpen, isWorkActive, isDisconnected, experimentId, status?.job_id, finalJob?.state]);

  // Submission handler with in-flight ref, stable idempotency, and reconciliation
  const handleSubmitFinalization = async () => {
    if (isSubmittingRef.current || !experimentId) return;

    const targetCand = candidateCache[selectedCandidateId];
    if (!targetCand || !targetCand.candidate_digest || !acknowledged) return;

    isSubmittingRef.current = true;
    setIsSubmitting(true);
    setStatusError(null);

    if (!submissionKeyRef.current) {
      submissionKeyRef.current = `finalization-intent-${experimentId}-${targetCand.candidate_id}-${Date.now()}`;
    }
    const idempotencyKey = submissionKeyRef.current;
    const currentGen = generationRef.current;

    try {
      const res = await apiClient.reserveFinalization(experimentId, {
        candidate_id: targetCand.candidate_id,
        expected_digest: targetCand.candidate_digest,
        acknowledge: true,
        idempotency_key: idempotencyKey,
      });

      if (generationRef.current !== currentGen) return;

      const convertedStatus: FinalizationStatusResponse = {
        scope_id: res.scope_id,
        state: res.state,
        finalization_id: res.finalization_id,
        experiment_id: res.experiment_id,
        candidate_id: res.candidate_id,
        candidate_digest: res.candidate_digest,
        job_id: res.job_id,
        evaluation_started_at: null,
        audit: [],
        result: res.result,
      };
      setStatus(convertedStatus);
      onStatusChange?.(convertedStatus);

      // Fetch fresh status to populate audit and job
      await fetchStatus();
    } catch (err) {
      if (generationRef.current !== currentGen) return;

      // Reconcile ambiguous failures via GET status before showing error
      try {
        const reconciled = await apiClient.getFinalizationStatus(experimentId);
        if (reconciled && reconciled.state !== "unselected") {
          setStatus(reconciled);
          onStatusChange?.(reconciled);
          return;
        }
      } catch {
        // Reconcile failed, keep error
      }

      if (err instanceof ApiError) {
        setStatusError(`Finalization reservation failed (${err.code}): ${err.message}`);
      } else if (err instanceof Error) {
        setStatusError(err.message);
      } else {
        setStatusError("An unknown error occurred during finalization submission.");
      }
    } finally {
      isSubmittingRef.current = false;
      if (generationRef.current === currentGen) {
        setIsSubmitting(false);
      }
    }
  };

  // Pre-start retry handler with stable retry idempotency key
  const handleRetryPreEvaluation = async () => {
    if (isRetryingRef.current || !experimentId) return;

    isRetryingRef.current = true;
    setIsRetrying(true);
    setStatusError(null);

    if (!retryKeyRef.current) {
      retryKeyRef.current = `retry-${status?.finalization_id || experimentId}-${Date.now()}`;
    }
    const idempotencyKey = retryKeyRef.current;
    const currentGen = generationRef.current;

    try {
      const jobRes = await apiClient.retryFinalization(experimentId, idempotencyKey);
      if (generationRef.current !== currentGen) return;
      setFinalJob(jobRes);
      await fetchStatus();
    } catch (err) {
      if (generationRef.current !== currentGen) return;
      if (err instanceof ApiError) {
        setStatusError(`Retry failed (${err.code}): ${err.message}`);
      } else if (err instanceof Error) {
        setStatusError(err.message);
      } else {
        setStatusError("An unknown error occurred during retry.");
      }
    } finally {
      isRetryingRef.current = false;
      if (generationRef.current === currentGen) {
        setIsRetrying(false);
      }
    }
  };

  // Reconnect after disconnection
  const handleReconnect = () => {
    setIsDisconnected(false);
    fetchStatus();
  };

  // Render trigger when closed
  if (!isOpen) {
    return (
      <div className="pt-2">
        <Button
          id="open-finalization-btn"
          onClick={onToggleOpen}
          variant="outline"
          className="flex items-center space-x-2 border-indigo-200 text-indigo-700 hover:bg-indigo-50"
        >
          <Lock className="h-4 w-4" />
          <span>Open Final Evaluation</span>
        </Button>
      </div>
    );
  }

  // Active candidate to display (either from backend reservation status or user selection)
  const activeCandidateId =
    status && status.state !== "unselected" && status.candidate_id
      ? status.candidate_id
      : selectedCandidateId;

  const activeCandidate = activeCandidateId ? candidateCache[activeCandidateId] : null;

  // Determine state locks
  const isPostStartLocked =
    status !== null &&
    (status.evaluation_started_at !== null ||
      status.state === "evaluating" ||
      status.state === "evaluated" ||
      status.state === "locked_failed" ||
      status.state === "consumed");

  const isRetryablePreEvaluation =
    status !== null &&
    status.state === "retryable_pre_evaluation" &&
    !status.evaluation_started_at;

  const isUnselected = status === null || status.state === "unselected";

  return (
    <Card id="final-evaluation-card" className="border-indigo-200 bg-white">
      <CardHeader>
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <Lock className="h-5 w-5 text-indigo-600" />
            <CardTitle className="text-base font-medium">Final Holdout Evaluation</CardTitle>
          </div>
          <div className="flex items-center space-x-2">
            {status && (
              <Badge id="final-status-badge" className="capitalize bg-indigo-100 text-indigo-800 border-indigo-200">
                {status.state.replace(/_/g, " ")}
              </Badge>
            )}
            <Button
              id="close-finalization-btn"
              onClick={onToggleOpen}
              variant="ghost"
              size="sm"
              className="h-8 w-8 p-0"
              aria-label="Close Final Evaluation"
            >
              <ChevronUp className="h-4 w-4" />
            </Button>
          </div>
        </div>
        <CardDescription>
          Holdout evaluation is strictly one-time. Reserving a candidate locks your selection and issues a single-use capability to evaluate the frozen holdout dataset.
        </CardDescription>
      </CardHeader>

      <CardContent className="space-y-6">
        {/* Error Alert */}
        {statusError && (
          <Alert variant="destructive" id="finalization-error">
            <AlertCircle className="h-4 w-4" />
            <AlertTitle>Finalization Error</AlertTitle>
            <AlertDescription>{statusError}</AlertDescription>
          </Alert>
        )}

        {/* Disconnection Alert */}
        {isDisconnected && (
          <Alert variant="destructive" id="finalization-disconnected-alert" className="border-amber-300 bg-amber-50 text-amber-900">
            <AlertCircle className="h-4 w-4 text-amber-600" />
            <AlertTitle>Connection Paused</AlertTitle>
            <AlertDescription className="space-y-2">
              <p>Network connection lost while monitoring finalization. Polling has been paused.</p>
              <Button
                id="finalization-reconnect-btn"
                onClick={handleReconnect}
                size="sm"
                className="bg-amber-600 hover:bg-amber-700 text-white"
              >
                <RefreshCw className="h-3.5 w-3.5 mr-1" />
                Reconnect / Refresh Status
              </Button>
            </AlertDescription>
          </Alert>
        )}

        {/* Loading Indicator */}
        {statusLoading && !status && (
          <div id="finalization-loading" className="flex items-center space-x-2 text-sm text-slate-500 py-4">
            <RefreshCw className="h-4 w-4 animate-spin text-indigo-600" />
            <span>Loading finalization status...</span>
          </div>
        )}

        {/* 1. SELECTION & ACKNOWLEDGEMENT (when unselected) */}
        {isUnselected && (
          <div id="final-selection-section" className="space-y-4 border rounded-lg p-4 bg-slate-50 border-slate-200">
            <div className="font-semibold text-sm text-slate-800">
              Select Candidate for Holdout Evaluation
            </div>
            {eligibleCandidates.length === 0 ? (
              <div id="no-eligible-candidates-alert" className="text-xs text-slate-600">
                No candidates from this CV experiment are currently eligible for final holdout evaluation. All outer folds must be completed successfully and a candidate digest must be available.
              </div>
            ) : (
              <div className="space-y-3">
                <div>
                  <label htmlFor="final-candidate-select" className="block text-xs font-medium text-slate-700 mb-1">
                    Eligible Candidate
                  </label>
                  <select
                    id="final-candidate-select"
                    value={selectedCandidateId}
                    onChange={(e) => setSelectedCandidateId(e.target.value)}
                    disabled={isSubmitting}
                    className="w-full text-xs font-mono border rounded px-3 py-2 bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                  >
                    {eligibleCandidates.map((c) => (
                      <option key={c.candidate_id} value={c.candidate_id}>
                        {c.family} (ID: {c.candidate_id.slice(0, 8)}..., Seed: {c.model_seed}, {c.primary_metric}:{" "}
                        {c.summary?.find((s) => s.name === c.primary_metric)?.mean?.toFixed(4) ?? "N/A"})
                      </option>
                    ))}
                  </select>
                </div>

                {/* Explicit Acknowledgement Checkbox */}
                <div className="pt-2">
                  <label
                    htmlFor={acknowledgeId}
                    className="flex items-start space-x-2 text-xs text-slate-700 cursor-pointer"
                  >
                    <input
                      type="checkbox"
                      id={acknowledgeId}
                      data-testid="final-acknowledge-checkbox"
                      checked={acknowledged}
                      onChange={(e) => setAcknowledged(e.target.checked)}
                      disabled={isSubmitting}
                      className="mt-0.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                    />
                    <span>
                      I understand and acknowledge that reserving holdout evaluation permanently freezes this model selection and holdout evaluation is strictly one-time.
                    </span>
                  </label>
                </div>

                {/* Submit Action */}
                <div className="pt-2 flex items-center space-x-3">
                  <Button
                    id="submit-finalization-btn"
                    onClick={handleSubmitFinalization}
                    disabled={!selectedCandidateId || !acknowledged || isSubmitting}
                    className="bg-indigo-600 hover:bg-indigo-700 text-white flex items-center space-x-2"
                  >
                    {isSubmitting ? (
                      <>
                        <RefreshCw className="h-4 w-4 animate-spin" />
                        <span>Reserving Finalization...</span>
                      </>
                    ) : (
                      <>
                        <Lock className="h-4 w-4" />
                        <span>Reserve & Evaluate Holdout</span>
                      </>
                    )}
                  </Button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* 2. FROZEN CANDIDATE SUMMARY */}
        {activeCandidate && (
          <div id="frozen-candidate-summary" className="border rounded-lg p-4 bg-slate-50 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-700">Frozen Candidate Summary</span>
              {status && status.state !== "unselected" && (
                <Badge variant="outline" className="text-indigo-700 border-indigo-300 text-[10px]">
                  Selection Locked
                </Badge>
              )}
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
              <div>
                <span className="text-slate-500 block">Candidate ID:</span>
                <span id="final-candidate-id" className="font-mono text-slate-800 break-all">
                  {activeCandidate.candidate_id}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Family:</span>
                <span id="final-candidate-family" className="font-medium text-slate-800">
                  {activeCandidate.family}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Model Seed:</span>
                <span id="final-candidate-seed" className="font-mono text-slate-800">
                  {activeCandidate.model_seed}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Primary Metric / Direction:</span>
                <span className="text-slate-800">
                  <span id="final-candidate-metric">{activeCandidate.primary_metric}</span> (
                  <span id="final-candidate-direction">{activeCandidate.direction}</span>)
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Primary CV Score:</span>
                <span id="final-candidate-score" className="font-mono font-medium text-slate-800">
                  {activeCandidate.summary?.find((s) => s.name === activeCandidate.primary_metric)?.mean?.toFixed(4) ?? "N/A"}
                </span>
              </div>
              <div className="col-span-2">
                <span className="text-slate-500 block">Candidate Digest (SHA-256):</span>
                <span id="final-candidate-digest" className="font-mono text-[10px] text-slate-700 break-all">
                  {status?.candidate_digest || activeCandidate.candidate_digest}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Split Hash:</span>
                <span id="final-split-hash" className="font-mono text-[10px] text-slate-700 break-all">
                  {activeCandidate.split_sha256}
                </span>
              </div>
            </div>
          </div>
        )}

        {/* 3. RETRY SECTION (only for retryable_pre_evaluation without evaluation_started_at) */}
        {isRetryablePreEvaluation && (
          <Alert id="finalization-retry-card" className="border-amber-300 bg-amber-50">
            <AlertCircle className="h-4 w-4 text-amber-600" />
            <AlertTitle className="text-amber-900">Pre-Evaluation Failure</AlertTitle>
            <AlertDescription className="text-amber-800 space-y-2">
              <p>
                An error or interruption occurred during refitting before holdout data access began. Because holdout data was never accessed, you can safely retry holdout evaluation for this exact model selection. Candidate selection and evaluation parameters remain permanently frozen.
              </p>
              <Button
                id="retry-finalization-btn"
                onClick={handleRetryPreEvaluation}
                disabled={isRetrying}
                className="bg-amber-600 hover:bg-amber-700 text-white flex items-center space-x-1.5"
              >
                {isRetrying ? (
                  <>
                    <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                    <span>Retrying...</span>
                  </>
                ) : (
                  <>
                    <RotateCcw className="h-3.5 w-3.5" />
                    <span>Retry Final Evaluation</span>
                  </>
                )}
              </Button>
            </AlertDescription>
          </Alert>
        )}

        {/* 4. POST-START LOCK ALERTS */}
        {status?.state === "locked_failed" && (
          <Alert variant="destructive" id="finalization-locked-failed">
            <AlertCircle className="h-4 w-4" />
            <AlertTitle>Holdout Evaluation Locked Failed</AlertTitle>
            <AlertDescription>
              Holdout evaluation commenced and the single-use holdout capability was issued, but evaluation failed or was interrupted. To guarantee scientific integrity and prevent multiple holdout disclosures, this evaluation scope is permanently consumed and cannot be retried.
            </AlertDescription>
          </Alert>
        )}

        {status?.state === "consumed" && (
          <Alert id="finalization-consumed" className="border-slate-300 bg-slate-50 text-slate-800">
            <Lock className="h-4 w-4 text-slate-600" />
            <AlertTitle>Evaluation Scope Consumed</AlertTitle>
            <AlertDescription>
              This evaluation scope has already been consumed. No further holdout evaluations or retries are permitted.
            </AlertDescription>
          </Alert>
        )}

        {/* 5. ACTIVE PROGRESS MONITORING */}
        {isWorkActive && (
          <div id="finalization-progress-card" className="border rounded-lg p-4 bg-indigo-50/50 space-y-2">
            <div className="flex items-center space-x-2 text-indigo-900 font-medium text-xs">
              <RefreshCw className="h-4 w-4 animate-spin text-indigo-600" />
              <span>
                {status?.state === "refitting"
                  ? "Refitting selected candidate on full training dataset..."
                  : status?.state === "evaluating"
                  ? "Evaluating frozen model on isolated holdout partition..."
                  : "Final evaluation queued / preparing..."}
              </span>
            </div>
            {finalJob && (
              <div className="text-[11px] text-slate-600 flex space-x-4">
                <span>Job ID: <code className="font-mono">{finalJob.job_id.slice(0, 8)}</code></span>
                <span>Stage: <span className="font-semibold">{finalJob.stage}</span></span>
                <span>State: <span className="font-semibold">{finalJob.state}</span></span>
              </div>
            )}
          </div>
        )}

        {/* 6. EVALUATED RESULTS & PERSISTED DIAGNOSTICS */}
        {status?.state === "evaluated" && (
          <div id="final-results-card" className="space-y-6 pt-2">
            <div className="flex items-center justify-between border-b pb-3">
              <div className="flex items-center space-x-2">
                <ShieldCheck className="h-5 w-5 text-emerald-600" />
                <h3 className="text-sm font-semibold text-slate-800">
                  Final Holdout Evaluation Results
                </h3>
              </div>
              <Badge className="bg-emerald-100 text-emerald-800 border-emerald-300">
                Holdout Evaluated
              </Badge>
            </div>

            {/* Unavailable Result Check */}
            {!status.result ? (
              <div id="final-result-unavailable" className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded p-3">
                Final holdout evaluation completed, but result payload is unavailable from the server.
              </div>
            ) : (
              <div className="space-y-6">
                {/* Evaluated candidate header info */}
                <div className="text-xs text-slate-600 flex flex-wrap gap-4 bg-slate-50 p-3 rounded">
                  <div>
                    Evaluated Candidate:{" "}
                    <span id="final-evaluated-candidate-id" className="font-mono font-medium text-slate-900">
                      {status.result.candidate_id}
                    </span>
                  </div>
                  <div>
                    Task: <span className="font-medium text-slate-900 capitalize">{status.result.task.replace(/_/g, " ")}</span>
                  </div>
                  <div>
                    Evaluation Duration:{" "}
                    <span className="font-mono text-slate-900">{status.result.evaluation_seconds.toFixed(2)}s</span>
                  </div>
                  <div>
                    Evaluated At:{" "}
                    <span className="font-mono text-slate-900">{status.result.evaluated_at}</span>
                  </div>
                </div>

                {/* Scalar Metrics Table */}
                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-700">Scalar Metrics (Full Holdout Population)</div>
                  <div className="border rounded overflow-hidden">
                    <table id="final-metrics-table" className="min-w-full text-xs">
                      <thead>
                        <tr className="bg-slate-100 text-slate-700">
                          <th className="py-2 px-3 text-left font-medium">Metric</th>
                          <th className="py-2 px-3 text-right font-medium">Holdout Value</th>
                          <th className="py-2 px-3 text-left font-medium">Status / Reason</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200">
                        {status.result.metrics.metrics.map((m) => {
                          const isPrimary = m.name === status?.result?.primary_metric;
                          return (
                            <tr
                              key={m.name}
                              className={isPrimary ? "bg-amber-50/70 font-semibold" : "bg-white"}
                            >
                              <td className="py-2 px-3 font-mono">
                                {m.name}
                                {isPrimary && (
                                  <span className="text-[10px] text-amber-700 ml-1.5 font-normal">(Primary Metric)</span>
                                )}
                              </td>
                              <td
                                id={`final-metric-${m.name}`}
                                className="py-2 px-3 text-right font-mono text-slate-900"
                              >
                                {m.value !== null && Number.isFinite(m.value) ? m.value.toFixed(4) : "null"}
                              </td>
                              <td className="py-2 px-3 text-slate-500">
                                {m.value === null
                                  ? m.reason
                                    ? `Unavailable (${m.reason})`
                                    : "Undefined"
                                  : "Computed on full holdout"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Binary Classification Diagnostics: Confusion Matrix */}
                {status.result.task === "binary_classification" && status.result.metrics.confusion_matrix && (
                  <div id="final-classification-diagnostics" className="space-y-2">
                    <div className="text-xs font-semibold text-slate-700">
                      Confusion Matrix (Holdout Data)
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Actual rows (labels 0, 1) versus Predicted columns (labels 0, 1). Fixed 0.5 decision threshold.
                    </div>
                    <div className="inline-block border rounded overflow-hidden">
                      <table id="final-confusion-matrix" className="text-xs border-collapse">
                        <thead>
                          <tr className="bg-slate-100 text-slate-700">
                            <th className="py-2 px-4 border border-slate-200 text-left font-medium">
                              Actual \ Predicted
                            </th>
                            <th className="py-2 px-4 border border-slate-200 text-center font-medium">
                              Predicted 0
                            </th>
                            <th className="py-2 px-4 border border-slate-200 text-center font-medium">
                              Predicted 1
                            </th>
                          </tr>
                        </thead>
                        <tbody>
                          <tr>
                            <td className="py-2 px-4 border border-slate-200 font-medium bg-slate-50 text-slate-700">
                              Actual 0
                            </td>
                            <td id="cm-cell-0-0" className="py-2 px-4 border border-slate-200 text-center font-mono text-slate-900">
                              {status.result.metrics.confusion_matrix[0][0]}
                            </td>
                            <td id="cm-cell-0-1" className="py-2 px-4 border border-slate-200 text-center font-mono text-slate-900">
                              {status.result.metrics.confusion_matrix[0][1]}
                            </td>
                          </tr>
                          <tr>
                            <td className="py-2 px-4 border border-slate-200 font-medium bg-slate-50 text-slate-700">
                              Actual 1
                            </td>
                            <td id="cm-cell-1-0" className="py-2 px-4 border border-slate-200 text-center font-mono text-slate-900">
                              {status.result.metrics.confusion_matrix[1][0]}
                            </td>
                            <td id="cm-cell-1-1" className="py-2 px-4 border border-slate-200 text-center font-mono text-slate-900">
                              {status.result.metrics.confusion_matrix[1][1]}
                            </td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {/* Regression Diagnostics: Residuals vs Prediction Scatter + Table */}
                {status.result.task === "regression" && (
                  <div id="final-regression-diagnostics" className="space-y-4">
                    <div className="text-xs font-semibold text-slate-700">
                      Residuals vs. Prediction (Holdout Data)
                    </div>
                    {status.result.regression_residuals && status.result.regression_residuals.length > 0 ? (
                      <div className="space-y-3">
                        <div id="final-residuals-disclosure" className="text-[11px] text-slate-500">
                          Residual plot displays a bounded sample of up to 2,000 holdout observations (residual = truth - prediction); scalar metrics (MAE, RMSE, R²) are evaluated on the complete holdout dataset.
                        </div>

                        {/* Recharts Scatter Plot */}
                        <div id="final-residuals-chart" className="border rounded p-3 bg-white">
                          <ResponsiveContainer width="100%" height={240}>
                            <ScatterChart margin={{ top: 10, right: 30, left: 10, bottom: 20 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                              <XAxis
                                dataKey="prediction"
                                type="number"
                                name="Predicted"
                                label={{
                                  value: "Predicted Value",
                                  position: "insideBottom",
                                  offset: -10,
                                  fontSize: 11,
                                }}
                                tick={{ fontSize: 10 }}
                              />
                              <YAxis
                                dataKey="residual"
                                type="number"
                                name="Residual"
                                label={{
                                  value: "Residual (Truth - Prediction)",
                                  angle: -90,
                                  position: "insideLeft",
                                  fontSize: 11,
                                }}
                                tick={{ fontSize: 10 }}
                              />
                              <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                              <Legend verticalAlign="top" height={36} />
                              <Scatter
                                name="Holdout Residuals"
                                data={status.result.regression_residuals.map((pair, idx) => ({
                                  index: idx,
                                  prediction: pair[0],
                                  residual: pair[1],
                                }))}
                                fill="#dc2626"
                                isAnimationActive={false}
                              />
                            </ScatterChart>
                          </ResponsiveContainer>
                        </div>

                        {/* Accessible Table Equivalent */}
                        <div className="space-y-1">
                          <div className="text-[11px] font-medium text-slate-700">
                            Residuals Data Table (Accessible Equivalent)
                          </div>
                          <div className="max-h-48 overflow-y-auto border rounded">
                            <table id="final-residuals-table" className="min-w-full text-xs">
                              <thead className="bg-slate-100 text-slate-700 sticky top-0">
                                <tr>
                                  <th className="py-1.5 px-3 text-left font-medium">Sample #</th>
                                  <th className="py-1.5 px-3 text-right font-medium">Predicted</th>
                                  <th className="py-1.5 px-3 text-right font-medium">Residual (Truth - Prediction)</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-slate-100">
                                {status.result.regression_residuals.slice(0, 100).map((pair, idx) => (
                                  <tr key={idx} className="hover:bg-slate-50 font-mono">
                                    <td className="py-1 px-3 text-slate-500">{idx + 1}</td>
                                    <td className="py-1 px-3 text-right text-slate-900">{pair[0].toFixed(4)}</td>
                                    <td className="py-1 px-3 text-right text-slate-900">{pair[1].toFixed(4)}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                          {status.result.regression_residuals.length > 100 && (
                            <div className="text-[10px] text-slate-400">
                              Showing first 100 of {status.result.regression_residuals.length} bounded sample points in table.
                            </div>
                          )}
                        </div>
                      </div>
                    ) : (
                      <div id="final-residuals-not-recorded" className="text-xs text-slate-500 bg-slate-50 border rounded p-3">
                        Residual sample: not recorded (legacy result bundle).
                      </div>
                    )}
                  </div>
                )}

                {/* Audit Trail */}
                {status.audit && status.audit.length > 0 && (
                  <div id="final-audit-trail-section" className="space-y-2 border-t pt-4">
                    <div className="text-xs font-semibold text-slate-700">Audit Trail (Immutable Events)</div>
                    <div className="border rounded overflow-hidden">
                      <table id="final-audit-trail-table" className="min-w-full text-[11px]">
                        <thead>
                          <tr className="bg-slate-100 text-slate-700">
                            <th className="py-1.5 px-3 text-left font-medium">Occurred At</th>
                            <th className="py-1.5 px-3 text-left font-medium">Actor</th>
                            <th className="py-1.5 px-3 text-left font-medium">Event</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-200">
                          {status.audit.map((entry, idx) => (
                            <tr key={idx} className="bg-white">
                              <td className="py-1.5 px-3 font-mono text-slate-500">{entry.occurred_at}</td>
                              <td className="py-1.5 px-3 font-mono text-slate-700">{entry.actor}</td>
                              <td className="py-1.5 px-3 font-medium text-slate-900">{entry.event}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
};
