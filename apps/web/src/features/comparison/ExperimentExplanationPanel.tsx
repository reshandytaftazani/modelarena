import React, { useEffect, useRef, useState } from "react";
import { BookOpen, Cpu, ShieldCheck, AlertTriangle, CheckCircle2, Info } from "lucide-react";
import type { ModelArenaClient } from "../../lib/api";
import type { ExperimentExplanation, ExplanationSeverity } from "../../lib/types";
import { Badge } from "../../components/ui/badge";
import { Button } from "../../components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "../../components/ui/card";

interface ExperimentExplanationPanelProps {
  experimentId: string;
  jobId: string | null;
  finalizationState?: string | null;
  apiClient: ModelArenaClient;
  token: string;
}

const SEVERITY_STYLES: Record<ExplanationSeverity, string> = {
  positive: "border-emerald-200 bg-emerald-50/50 text-emerald-950",
  warning: "border-amber-200 bg-amber-50/60 text-amber-950",
  info: "border-slate-200 bg-slate-50/70 text-slate-900",
};

function SeverityIcon({ severity }: { severity: ExplanationSeverity }) {
  if (severity === "positive") {
    return <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0 mt-0.5" />;
  }
  if (severity === "warning") {
    return <AlertTriangle className="h-3.5 w-3.5 text-amber-600 shrink-0 mt-0.5" />;
  }
  return <Info className="h-3.5 w-3.5 text-slate-500 shrink-0 mt-0.5" />;
}

export const ExperimentExplanationPanel: React.FC<ExperimentExplanationPanelProps> = React.memo(
  ({ experimentId, jobId, finalizationState, apiClient, token }) => {
    const scopeKey = `${experimentId}:${jobId ?? ""}`;
    const [explanation, setExplanation] = useState<ExperimentExplanation | null>(null);
    const [loading, setLoading] = useState<boolean>(false);
    const [unavailable, setUnavailable] = useState<boolean>(false);
    // Bind local-LLM opt-in synchronously to the current (experimentId, jobId) identity.
    const [llmOptInScope, setLlmOptInScope] = useState<string | null>(null);
    const useLocalLlm = llmOptInScope === scopeKey;

    const requestIdRef = useRef<number>(0);
    const lastIdentityRef = useRef<string>("");

    useEffect(() => {
      const trimmedToken = token.trim();
      const identityKey = `${scopeKey}:${trimmedToken}`;
      const identityChanged = lastIdentityRef.current !== identityKey;
      lastIdentityRef.current = identityKey;

      if (!experimentId || !trimmedToken) {
        requestIdRef.current += 1;
        setExplanation(null);
        setLoading(false);
        setUnavailable(false);
        return;
      }

      if (identityChanged) {
        setExplanation(null);
      }

      let cancelled = false;
      const reqId = ++requestIdRef.current;
      setLoading(true);
      setUnavailable(false);

      apiClient
        .getExperimentExplanation(experimentId, useLocalLlm)
        .then((data) => {
          if (cancelled || reqId !== requestIdRef.current) {
            return;
          }
          if (data.experiment_id !== experimentId || data.job_id !== jobId) {
            setExplanation(null);
            setUnavailable(true);
            setLoading(false);
            return;
          }
          setExplanation(data);
          setLoading(false);
        })
        .catch(() => {
          if (cancelled || reqId !== requestIdRef.current) {
            return;
          }
          setExplanation(null);
          setUnavailable(true);
          setLoading(false);
        });

      return () => {
        cancelled = true;
        requestIdRef.current += 1;
      };
    }, [apiClient, experimentId, jobId, scopeKey, finalizationState, token, useLocalLlm]);

    const matchesCurrentIdentity =
      explanation !== null &&
      explanation.experiment_id === experimentId &&
      explanation.job_id === jobId;
    const activeExplanation = matchesCurrentIdentity ? explanation : null;

    if (unavailable && !activeExplanation) {
      return null;
    }

    return (
      <Card id="experiment-explanation-card" className="mt-6 border-slate-200">
        <CardHeader className="pb-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-slate-700" />
              <CardTitle className="text-base">Observed-Metric Commentary</CardTitle>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {activeExplanation && (
                <>
                  <Badge
                    id="explanation-scope-badge"
                    variant="outline"
                    className="font-mono text-[11px]"
                  >
                    {activeExplanation.partition_scope}
                  </Badge>
                  <Badge
                    id="explanation-engine-badge"
                    variant="secondary"
                    className="text-[11px]"
                  >
                    {activeExplanation.engine === "local_llm"
                      ? "Local LLM (Ollama)"
                      : "Deterministic Rules"}
                  </Badge>
                </>
              )}
              <Button
                id="explanation-local-llm-btn"
                type="button"
                size="sm"
                variant={useLocalLlm ? "default" : "outline"}
                className="h-7 text-xs gap-1.5"
                disabled={loading}
                onClick={() =>
                  setLlmOptInScope((prev) => (prev === scopeKey ? null : scopeKey))
                }
                title="Opt-in local-only 127.0.0.1 Ollama adapter (requires Ollama daemon cloud.disabled=true); falls back to deterministic rules if offline or cloud is enabled. Zero cloud APIs."
              >
                <Cpu className="h-3.5 w-3.5" />
                {useLocalLlm ? "Use Rule-Based" : "Try Local LLM (Ollama)"}
              </Button>
            </div>
          </div>
          <CardDescription className="text-xs text-slate-500">
            Generated strictly from persisted CV/profile manifests
            {activeExplanation?.holdout_disclosed
              ? " and the evaluated one-time holdout result."
              : " (holdout remains locked and undisclosed)."}
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-3">
          {loading && !activeExplanation && (
            <div id="explanation-loading" className="text-xs text-slate-500 italic">
              Generating observed-metric commentary...
            </div>
          )}

          {activeExplanation && (
            <>
              <div
                id="explanation-headline"
                className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-900 flex items-center gap-2"
              >
                <ShieldCheck className="h-4 w-4 text-slate-600 shrink-0" />
                <span>{activeExplanation.headline}</span>
              </div>

              {activeExplanation.llm_narrative && (
                <div
                  id="explanation-llm-narrative"
                  className="rounded-md border border-sky-200 bg-sky-50/60 p-3 text-xs text-sky-950 leading-relaxed"
                >
                  <div className="font-semibold text-[11px] uppercase tracking-wide text-sky-800 mb-1">
                    Local Ollama Narrative (127.0.0.1)
                  </div>
                  <p>{activeExplanation.llm_narrative}</p>
                </div>
              )}

              {activeExplanation.fallback_used && (
                <div
                  id="explanation-fallback-note"
                  className="rounded-md border border-amber-200 bg-amber-50/70 px-3 py-2 text-[11px] text-amber-900"
                >
                  Local Ollama unavailable (
                  <code className="font-mono">
                    {activeExplanation.fallback_reason || "fallback"}
                  </code>
                  ); displaying deterministic rule-based commentary.
                </div>
              )}

              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                {activeExplanation.sections.map((section) => (
                  <div
                    key={section.key}
                    data-testid={`explanation-section-${section.key}`}
                    className={`rounded-md border p-3 text-xs space-y-1.5 ${SEVERITY_STYLES[section.severity]} ${
                      section.key === "holdout" ? "md:col-span-2" : ""
                    }`}
                  >
                    <div className="flex items-start gap-2">
                      <SeverityIcon severity={section.severity} />
                      <div className="space-y-1 min-w-0">
                        <div className="font-semibold text-slate-900">{section.title}</div>
                        <p className="text-slate-800 leading-relaxed">{section.summary}</p>
                      </div>
                    </div>
                    {section.details.length > 0 && (
                      <ul className="list-disc pl-6 space-y-0.5 text-[11px] text-slate-600 leading-relaxed">
                        {section.details.map((item, idx) => (
                          <li key={idx}>{item}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                ))}
              </div>
            </>
          )}
        </CardContent>
      </Card>
    );
  },
);
