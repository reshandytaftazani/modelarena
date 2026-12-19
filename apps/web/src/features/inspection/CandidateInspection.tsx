import React, { useState } from "react";
import {
  CandidateResponse,
  EpochLoss,
  DiagnosticPoint,
} from "../../lib/types";
import {
  Card,
  CardHeader,
  CardTitle,
  CardDescription,
  CardContent,
} from "../../components/ui/card";
import { Badge } from "../../components/ui/badge";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
  ScatterChart,
  Scatter,
} from "recharts";
import { PermutationImportanceSection } from "./PermutationImportanceSection";

interface CandidateInspectionProps {
  candidate: CandidateResponse | null;
  loading: boolean;
  error: string | null;
  onClearSelection?: () => void;
}

export const CandidateInspection: React.FC<CandidateInspectionProps> = React.memo(({
  candidate,
  loading,
  error,
  onClearSelection,
}) => {
  const [selectedFoldIndex, setSelectedFoldIndex] = useState<number>(0);

  // If loading
  if (loading) {
    return (
      <Card id="candidate-inspection-card" className="mt-6 border-slate-300">
        <CardHeader>
          <CardTitle className="text-base text-slate-900">
            Candidate Inspection & Persisted Diagnostics
          </CardTitle>
          <CardDescription className="text-xs text-slate-500">
            Loading candidate details from backend...
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div
            id="inspection-loading"
            className="p-6 text-center text-xs text-slate-500 font-mono"
          >
            Loading candidate details...
          </div>
        </CardContent>
      </Card>
    );
  }

  // If error
  if (error) {
    return (
      <Card id="candidate-inspection-card" className="mt-6 border-rose-300">
        <CardHeader>
          <CardTitle className="text-base text-rose-900">
            Candidate Inspection & Persisted Diagnostics
          </CardTitle>
          <CardDescription className="text-xs text-rose-600">
            Failed to retrieve candidate details.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div
            id="inspection-error"
            role="alert"
            className="p-4 rounded border border-rose-200 bg-rose-50 text-xs text-rose-700 font-mono"
          >
            {error}
          </div>
        </CardContent>
      </Card>
    );
  }

  // If no candidate selected
  if (!candidate) {
    return (
      <Card id="candidate-inspection-card" className="mt-6 border-slate-200">
        <CardHeader>
          <CardTitle className="text-base text-slate-900">
            Candidate Inspection & Persisted Diagnostics
          </CardTitle>
          <CardDescription className="text-xs text-slate-500">
            Inspect per-fold loss curves, binary ROC/PR curves, confusion matrices, and regression residual plots.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div
            id="inspection-empty"
            className="p-6 text-center text-xs text-slate-500 bg-slate-50 rounded border border-dashed border-slate-200"
          >
            Select a candidate from the leaderboard above to inspect per-fold curves and diagnostics.
          </div>
        </CardContent>
      </Card>
    );
  }

  // Active fold selection for MLP
  const folds = candidate.folds || [];
  const activeFold =
    folds.find((f) => f.fold_index === selectedFoldIndex) ||
    folds[0] ||
    null;

  // Diagnostic metrics bundle & curves
  const diagnostics = candidate.diagnostics;
  const oofMetrics = diagnostics?.metrics;
  const permImportance = diagnostics?.permutation_importance ?? null;
  const apMetric = oofMetrics?.metrics?.find(
    (m) => m.name === "average_precision",
  );

  // Formatting helper
  const formatNum = (val: number | null | undefined, digits: number = 4): string => {
    if (val === null || val === undefined || !Number.isFinite(val)) {
      return "null";
    }
    return val.toFixed(digits);
  };

  return (
    <Card id="candidate-inspection-card" className="mt-6 border-slate-300">
      <CardHeader className="pb-3 border-b border-slate-100">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="flex items-center gap-2">
              <CardTitle className="text-base font-semibold text-slate-900">
                Candidate Inspection:{" "}
                <span id="inspection-candidate-family" className="font-bold text-sky-700">
                  {candidate.family}
                </span>
              </CardTitle>
              {candidate.eligible ? (
                <Badge
                  id="inspection-eligible-badge"
                  variant="outline"
                  className="text-emerald-700 border-emerald-300 bg-emerald-50 text-[11px]"
                >
                  Eligible
                </Badge>
              ) : (
                <Badge
                  id="inspection-ineligible-badge"
                  variant="destructive"
                  className="text-[11px]"
                >
                  Ineligible / Failed
                </Badge>
              )}
            </div>
            <CardDescription className="text-xs text-slate-500 mt-1 flex flex-wrap gap-x-4 gap-y-1">
              <span>
                Candidate ID:{" "}
                <span id="inspection-candidate-id" className="font-mono text-slate-700">
                  {candidate.candidate_id}
                </span>
              </span>
              <span>
                Task:{" "}
                <span id="inspection-candidate-task" className="font-medium text-slate-700">
                  {candidate.task}
                </span>
              </span>
              <span>
                Model Seed:{" "}
                <span id="inspection-candidate-seed" className="font-mono text-slate-700">
                  {candidate.model_seed}
                </span>
              </span>
              <span>
                Partition:{" "}
                <Badge
                  id="diagnostics-partition"
                  variant="secondary"
                  className="font-mono text-[10px] bg-slate-100 text-slate-700"
                >
                  {diagnostics?.partition || "out_of_fold_training"}
                </Badge>
              </span>
            </CardDescription>
          </div>
          {onClearSelection && (
            <button
              id="clear-inspection-button"
              type="button"
              onClick={onClearSelection}
              className="text-xs text-slate-500 hover:text-slate-700 underline"
            >
              Close Inspection
            </button>
          )}
        </div>
      </CardHeader>

      <CardContent className="space-y-6 pt-4">
        {/* Educational Explanations & Boundaries */}
        <div
          id="inspection-explanations"
          className="rounded-md border border-sky-200 bg-sky-50/50 p-4 space-y-2 text-xs text-sky-950"
        >
          <div className="font-semibold text-sky-900 text-xs">
            Methodology & Data Boundaries
          </div>
          <p id="cv-holdout-explanation" className="leading-relaxed">
            <strong>Cross-Validation & Holdout Boundary:</strong> Cross-validation
            on the training set supports candidate comparison and model selection.
            The 20% holdout split remains strictly isolated and reserved for
            one-time evaluation of the frozen winning model. Model seed
            influences weight initialization and stochastic training dynamics; seed
            differences reflect sampling variation, not intrinsic architectural
            superiority.
          </p>
          <p id="oof-pooling-explanation" className="leading-relaxed">
            <strong>Out-of-Fold Diagnostics:</strong> Diagnostic curves and metrics
            below are computed on pooled out-of-fold (OOF) predictions across
            training folds (partition: <code>out_of_fold_training</code>). This
            pooled evaluation is distinct from the leaderboard's arithmetic mean
            and standard deviation across individual folds.
          </p>
          <p id="sampling-explanation" className="leading-relaxed">
            <strong>Point Sampling:</strong> For responsive rendering, scatter
            plots and curves may display a bounded representative sample of points
            (up to backend cap), while backend diagnostic scalar metrics cover the
            complete out-of-fold population without downsampling.
          </p>
        </div>

        {/* MLP Loss Curves Section */}
        <div id="mlp-loss-curves-section" className="space-y-3">
          <div className="border-b pb-2">
            <h3 className="text-sm font-semibold text-slate-900">
              Per-Fold Training & Inner Validation Loss Curves
            </h3>
            <p className="text-xs text-slate-500">
              PyTorch MLP epoch loss curves per cross-validation fold.
            </p>
          </div>

          {candidate.family !== "mlp" ? (
            <div
              id="loss-curve-not-applicable"
              className="p-4 rounded border bg-slate-50 text-xs text-slate-600"
            >
              Not applicable: Classical models do not produce epoch loss curves.
            </div>
          ) : (
            <div className="space-y-3">
              {/* Fold Selector Controls */}
              <div
                className="flex flex-wrap items-center gap-2"
                role="tablist"
                aria-label="Fold selection for loss curves"
              >
                <span className="text-xs font-medium text-slate-600 mr-1">
                  Select Fold:
                </span>
                {folds.map((f) => {
                  const isSelected = activeFold?.fold_index === f.fold_index;
                  return (
                    <button
                      key={f.fold_index}
                      id={`loss-fold-tab-${f.fold_index}`}
                      type="button"
                      role="tab"
                      aria-selected={isSelected}
                      onClick={() => setSelectedFoldIndex(f.fold_index)}
                      className={`px-3 py-1 text-xs rounded border font-mono transition-colors ${
                        isSelected
                          ? "bg-slate-900 text-white border-slate-900 font-semibold"
                          : "bg-white text-slate-700 hover:bg-slate-100 border-slate-200"
                      }`}
                    >
                      Fold {f.fold_index}
                    </button>
                  );
                })}
              </div>

              {/* Active Fold Metadata & Warning */}
              {activeFold && (
                <div className="p-3 bg-slate-50 rounded border text-xs space-y-1">
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                    <span className="font-semibold text-slate-800">
                      Fold Index:{" "}
                      <span id="active-fold-index" className="font-mono">
                        {activeFold.fold_index}
                      </span>
                    </span>
                    <span>
                      Status:{" "}
                      <span
                        id="active-fold-status"
                        className={`font-semibold ${
                          activeFold.status === "completed"
                            ? "text-emerald-700"
                            : "text-rose-700"
                        }`}
                      >
                        {activeFold.status}
                      </span>
                    </span>
                    {activeFold.epochs_trained !== null && (
                      <span>
                        Epochs Trained:{" "}
                        <span id="active-fold-epochs" className="font-mono">
                          {activeFold.epochs_trained}
                        </span>
                      </span>
                    )}
                    {activeFold.best_epoch !== null && (
                      <span>
                        Best Epoch:{" "}
                        <span id="active-fold-best-epoch" className="font-mono">
                          {activeFold.best_epoch}
                        </span>
                      </span>
                    )}
                    {activeFold.stop_reason && (
                      <span>
                        Stop Reason:{" "}
                        <span id="active-fold-stop-reason" className="font-mono text-slate-600">
                          {activeFold.stop_reason}
                        </span>
                      </span>
                    )}
                  </div>
                  {activeFold.error && (
                    <div
                      id="active-fold-error"
                      className="text-rose-700 font-mono mt-1"
                    >
                      Fold Error: {activeFold.error}
                    </div>
                  )}
                </div>
              )}

              {/* Inner Validation Loss Explanation */}
              <div
                id="val-loss-explanation"
                className="text-[11px] text-amber-900 bg-amber-50/80 border border-amber-200 rounded p-2.5 leading-relaxed"
              >
                <strong>Educational Note:</strong> <code>val_loss</code> is the
                fold-local <strong>INNER</strong> early-stopping validation loss,
                not outer-CV validation performance and not holdout performance.
                Outer-CV evaluates generalizability across folds; holdout remains
                strictly unread.
              </div>

              {/* Empty / Error Loss Curve State */}
              {!activeFold?.loss_curve || activeFold.loss_curve.length === 0 ? (
                <div
                  id="loss-curve-empty"
                  className="p-4 rounded border border-amber-200 bg-amber-50 text-xs text-amber-800"
                >
                  Loss curve unavailable for Fold {activeFold?.fold_index ?? "selected"}:{" "}
                  {activeFold?.error || activeFold?.stop_reason || "No loss records recorded."}
                </div>
              ) : (
                <div className="space-y-3">
                  {/* Recharts Loss Curve Chart */}
                  <div
                    id="loss-curve-chart"
                    className="h-64 w-full bg-white p-2 rounded border"
                  >
                    <ResponsiveContainer width="100%" height={240}>
                      <LineChart
                        data={activeFold.loss_curve}
                        margin={{ top: 10, right: 30, left: 10, bottom: 20 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis
                          dataKey="epoch"
                          label={{
                            value: "Epoch",
                            position: "insideBottom",
                            offset: -10,
                            fontSize: 11,
                          }}
                          tick={{ fontSize: 10 }}
                        />
                        <YAxis
                          label={{
                            value: "Loss",
                            angle: -90,
                            position: "insideLeft",
                            fontSize: 11,
                          }}
                          tick={{ fontSize: 10 }}
                        />
                        <Tooltip />
                        <Legend verticalAlign="top" height={36} />
                        <Line
                          type="monotone"
                          dataKey="train_loss"
                          name="Train Loss"
                          stroke="#2563eb"
                          strokeWidth={2}
                          dot={{ r: 2 }}
                          isAnimationActive={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="val_loss"
                          name="Inner Validation Loss"
                          stroke="#dc2626"
                          strokeWidth={2}
                          dot={{ r: 2 }}
                          isAnimationActive={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>

                  {/* Accessible Table Equivalent for Loss Curve */}
                  <div className="space-y-1">
                    <div className="text-xs font-semibold text-slate-700">
                      Loss Curve Data Table (Fold {activeFold.fold_index}):
                    </div>
                    <div className="overflow-x-auto max-h-48 border rounded bg-white">
                      <table
                        id={`loss-curve-table-fold-${activeFold.fold_index}`}
                        aria-label={`Fold ${activeFold.fold_index} loss curve table`}
                        className="w-full text-xs text-left"
                      >
                        <thead className="border-b bg-slate-50 text-slate-600 sticky top-0">
                          <tr>
                            <th className="py-1.5 px-3 border-r font-semibold">
                              Epoch
                            </th>
                            <th className="py-1.5 px-3 border-r font-semibold">
                              Train Loss
                            </th>
                            <th className="py-1.5 px-3 font-semibold">
                              Inner Validation Loss
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y text-slate-700">
                          {activeFold.loss_curve.map((entry: EpochLoss) => (
                            <tr
                              key={entry.epoch}
                              data-epoch={entry.epoch}
                              className="hover:bg-slate-50 font-mono"
                            >
                              <td className="py-1 px-3 border-r epoch-cell">
                                {entry.epoch}
                              </td>
                              <td className="py-1 px-3 border-r train-loss-cell">
                                {formatNum(entry.train_loss, 6)}
                              </td>
                              <td className="py-1 px-3 val-loss-cell">
                                {formatNum(entry.val_loss, 6)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Task-Specific Diagnostics Section */}
        <div id="diagnostics-section" className="space-y-4">
          <div className="border-b pb-2">
            <h3 className="text-sm font-semibold text-slate-900">
              Task-Specific Out-of-Fold Diagnostics
            </h3>
            <p className="text-xs text-slate-500">
              Persisted evaluation evidence pooled across held-out training folds.
            </p>
          </div>

          {!diagnostics ? (
            <div
              id="diagnostics-unavailable"
              className="p-4 rounded border border-slate-200 bg-slate-50 text-xs text-slate-600"
            >
              Diagnostics unavailable:{" "}
              {candidate.summary?.[0]?.reason ||
                "No diagnostic evidence recorded for this candidate."}
            </div>
          ) : candidate.task === "binary_classification" ? (
            /* Binary Classification Views: Confusion Matrix, ROC, PR */
            <div className="space-y-6">
              {/* Confusion Matrix */}
              <div id="confusion-matrix-section" className="space-y-2">
                <div className="text-xs font-semibold text-slate-800">
                  Confusion Matrix (Encoded Classes 0, 1)
                </div>
                <p className="text-[11px] text-slate-500">
                  Rows represent Actual labels; columns represent Predicted
                  labels in encoded order (0, 1).
                </p>
                {oofMetrics?.confusion_matrix ? (
                  <div className="overflow-x-auto">
                    <table
                      id="confusion-matrix-table"
                      aria-label="Confusion Matrix"
                      className="text-xs border text-center bg-white rounded"
                    >
                      <thead>
                        <tr>
                          <th className="py-2 px-4 border bg-slate-100 font-semibold text-slate-700">
                            Actual \ Predicted
                          </th>
                          <th className="py-2 px-4 border bg-slate-50 font-semibold text-slate-700">
                            Predicted 0
                          </th>
                          <th className="py-2 px-4 border bg-slate-50 font-semibold text-slate-700">
                            Predicted 1
                          </th>
                        </tr>
                      </thead>
                      <tbody className="font-mono">
                        <tr>
                          <th className="py-2 px-4 border bg-slate-50 text-left font-semibold text-slate-700">
                            Actual 0
                          </th>
                          <td
                            id="cm-actual-0-pred-0"
                            className="py-2 px-4 border bg-white text-slate-800 font-bold"
                          >
                            {oofMetrics.confusion_matrix[0][0]}
                          </td>
                          <td
                            id="cm-actual-0-pred-1"
                            className="py-2 px-4 border bg-white text-slate-800"
                          >
                            {oofMetrics.confusion_matrix[0][1]}
                          </td>
                        </tr>
                        <tr>
                          <th className="py-2 px-4 border bg-slate-50 text-left font-semibold text-slate-700">
                            Actual 1
                          </th>
                          <td
                            id="cm-actual-1-pred-0"
                            className="py-2 px-4 border bg-white text-slate-800"
                          >
                            {oofMetrics.confusion_matrix[1][0]}
                          </td>
                          <td
                            id="cm-actual-1-pred-1"
                            className="py-2 px-4 border bg-white text-slate-800 font-bold"
                          >
                            {oofMetrics.confusion_matrix[1][1]}
                          </td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div
                    id="confusion-matrix-unavailable"
                    className="text-xs text-slate-500 p-2 border rounded bg-slate-50"
                  >
                    Confusion matrix unavailable.
                  </div>
                )}
              </div>

              {/* Average Precision (AP) Label & Value */}
              <div
                id="average-precision-ap"
                className="p-3 bg-slate-50 rounded border flex items-center justify-between text-xs"
              >
                <span className="font-semibold text-slate-700">
                  Average precision (AP):
                </span>
                <span id="ap-value" className="font-mono font-bold text-slate-900">
                  {apMetric && apMetric.value !== null
                    ? apMetric.value.toFixed(4)
                    : apMetric?.reason || "null"}
                </span>
              </div>

              {/* ROC Curve */}
              <div id="roc-curve-section" className="space-y-2">
                <div className="text-xs font-semibold text-slate-800">
                  Receiver Operating Characteristic (ROC) Curve
                </div>
                <p className="text-[11px] text-slate-500">
                  ROC curve tuples represent (False Positive Rate, True Positive
                  Rate).
                </p>
                {diagnostics.roc_curve && diagnostics.roc_curve.length > 0 ? (
                  <div className="space-y-2">
                    <div
                      id="roc-curve-chart"
                      className="h-64 w-full bg-white p-2 rounded border"
                    >
                      <ResponsiveContainer width="100%" height={240}>
                        <LineChart
                          data={diagnostics.roc_curve.map(([fpr, tpr]) => ({
                            fpr,
                            tpr,
                          }))}
                          margin={{ top: 10, right: 30, left: 10, bottom: 20 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis
                            dataKey="fpr"
                            type="number"
                            domain={[0, 1]}
                            label={{
                              value: "False Positive Rate (FPR)",
                              position: "insideBottom",
                              offset: -10,
                              fontSize: 11,
                            }}
                            tick={{ fontSize: 10 }}
                          />
                          <YAxis
                            dataKey="tpr"
                            type="number"
                            domain={[0, 1]}
                            label={{
                              value: "True Positive Rate (TPR)",
                              angle: -90,
                              position: "insideLeft",
                              fontSize: 11,
                            }}
                            tick={{ fontSize: 10 }}
                          />
                          <Tooltip />
                          <Legend verticalAlign="top" height={36} />
                          <Line
                            type="monotone"
                            dataKey="tpr"
                            name="ROC (TPR vs FPR)"
                            stroke="#2563eb"
                            strokeWidth={2}
                            dot={false}
                            isAnimationActive={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>

                    {/* Accessible Table for ROC */}
                    <div className="overflow-x-auto max-h-40 border rounded bg-white">
                      <table
                        id="roc-curve-table"
                        aria-label="ROC curve data table"
                        className="w-full text-xs text-left"
                      >
                        <thead className="border-b bg-slate-50 text-slate-600 sticky top-0">
                          <tr>
                            <th className="py-1 px-3 border-r font-semibold">
                              False Positive Rate (FPR)
                            </th>
                            <th className="py-1 px-3 font-semibold">
                              True Positive Rate (TPR)
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y text-slate-700 font-mono">
                          {diagnostics.roc_curve.map(([fpr, tpr], i) => (
                            <tr key={i} className="hover:bg-slate-50">
                              <td className="py-1 px-3 border-r fpr-cell">
                                {formatNum(fpr, 4)}
                              </td>
                              <td className="py-1 px-3 tpr-cell">
                                {formatNum(tpr, 4)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : (
                  <div
                    id="roc-curve-empty"
                    className="p-3 rounded border bg-slate-50 text-xs text-slate-500"
                  >
                    ROC curve unavailable.
                  </div>
                )}
              </div>

              {/* Precision-Recall (PR) Curve */}
              <div id="pr-curve-section" className="space-y-2">
                <div className="text-xs font-semibold text-slate-800">
                  Precision-Recall (PR) Curve
                </div>
                <p className="text-[11px] text-slate-500">
                  PR curve tuples represent (Recall, Precision).
                </p>
                {diagnostics.pr_curve && diagnostics.pr_curve.length > 0 ? (
                  <div className="space-y-2">
                    <div
                      id="pr-curve-chart"
                      className="h-64 w-full bg-white p-2 rounded border"
                    >
                      <ResponsiveContainer width="100%" height={240}>
                        <LineChart
                          data={diagnostics.pr_curve.map(([recall, precision]) => ({
                            recall,
                            precision,
                          }))}
                          margin={{ top: 10, right: 30, left: 10, bottom: 20 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis
                            dataKey="recall"
                            type="number"
                            domain={[0, 1]}
                            label={{
                              value: "Recall",
                              position: "insideBottom",
                              offset: -10,
                              fontSize: 11,
                            }}
                            tick={{ fontSize: 10 }}
                          />
                          <YAxis
                            dataKey="precision"
                            type="number"
                            domain={[0, 1]}
                            label={{
                              value: "Precision",
                              angle: -90,
                              position: "insideLeft",
                              fontSize: 11,
                            }}
                            tick={{ fontSize: 10 }}
                          />
                          <Tooltip />
                          <Legend verticalAlign="top" height={36} />
                          <Line
                            type="monotone"
                            dataKey="precision"
                            name="Precision vs Recall"
                            stroke="#16a34a"
                            strokeWidth={2}
                            dot={false}
                            isAnimationActive={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>

                    {/* Accessible Table for PR */}
                    <div className="overflow-x-auto max-h-40 border rounded bg-white">
                      <table
                        id="pr-curve-table"
                        aria-label="PR curve data table"
                        className="w-full text-xs text-left"
                      >
                        <thead className="border-b bg-slate-50 text-slate-600 sticky top-0">
                          <tr>
                            <th className="py-1 px-3 border-r font-semibold">
                              Recall
                            </th>
                            <th className="py-1 px-3 font-semibold">
                              Precision
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y text-slate-700 font-mono">
                          {diagnostics.pr_curve.map(([recall, precision], i) => (
                            <tr key={i} className="hover:bg-slate-50">
                              <td className="py-1 px-3 border-r recall-cell">
                                {formatNum(recall, 4)}
                              </td>
                              <td className="py-1 px-3 precision-cell">
                                {formatNum(precision, 4)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : (
                  <div
                    id="pr-curve-empty"
                    className="p-3 rounded border bg-slate-50 text-xs text-slate-500"
                  >
                    PR curve unavailable.
                  </div>
                )}
              </div>
            </div>
          ) : candidate.task === "regression" ? (
            /* Regression Views: Predicted vs Actual, Residual vs Prediction */
            <div className="space-y-6">
              {/* Predicted versus Actual Plot */}
              <div id="pred-vs-actual-section" className="space-y-2">
                <div className="text-xs font-semibold text-slate-800">
                  Predicted versus Actual (Truth)
                </div>
                <p className="text-[11px] text-slate-500">
                  Target predictions versus persisted ground-truth values (generic units).
                </p>
                {diagnostics.points && diagnostics.points.length > 0 ? (
                  <div className="space-y-2">
                    <div
                      id="pred-vs-actual-chart"
                      className="h-64 w-full bg-white p-2 rounded border"
                    >
                      <ResponsiveContainer width="100%" height={240}>
                        <ScatterChart
                          margin={{ top: 10, right: 30, left: 10, bottom: 20 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis
                            dataKey="truth"
                            type="number"
                            name="Actual (Truth)"
                            label={{
                              value: "Actual Value (Truth)",
                              position: "insideBottom",
                              offset: -10,
                              fontSize: 11,
                            }}
                            tick={{ fontSize: 10 }}
                          />
                          <YAxis
                            dataKey="prediction"
                            type="number"
                            name="Predicted"
                            label={{
                              value: "Predicted Value",
                              angle: -90,
                              position: "insideLeft",
                              fontSize: 11,
                            }}
                            tick={{ fontSize: 10 }}
                          />
                          <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                          <Legend verticalAlign="top" height={36} />
                          <Scatter
                            name="Out-of-Fold Observations"
                            data={diagnostics.points}
                            fill="#2563eb"
                            isAnimationActive={false}
                          />
                        </ScatterChart>
                      </ResponsiveContainer>
                    </div>

                    {/* Accessible Table for Predicted vs Actual */}
                    <div className="overflow-x-auto max-h-40 border rounded bg-white">
                      <table
                        id="pred-vs-actual-table"
                        aria-label="Predicted vs Actual data table"
                        className="w-full text-xs text-left"
                      >
                        <thead className="border-b bg-slate-50 text-slate-600 sticky top-0">
                          <tr>
                            <th className="py-1 px-3 border-r font-semibold">
                              Row ID
                            </th>
                            <th className="py-1 px-3 border-r font-semibold">
                              Fold
                            </th>
                            <th className="py-1 px-3 border-r font-semibold">
                              Actual Value (Truth)
                            </th>
                            <th className="py-1 px-3 font-semibold">
                              Predicted Value
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y text-slate-700 font-mono">
                          {diagnostics.points.map((pt: DiagnosticPoint) => (
                            <tr
                              key={pt.row_id}
                              data-row-id={pt.row_id}
                              className="hover:bg-slate-50"
                            >
                              <td className="py-1 px-3 border-r">{pt.row_id}</td>
                              <td className="py-1 px-3 border-r">{pt.fold_index}</td>
                              <td className="py-1 px-3 border-r actual-cell">
                                {formatNum(pt.truth, 4)}
                              </td>
                              <td className="py-1 px-3 pred-cell">
                                {formatNum(pt.prediction, 4)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : (
                  <div
                    id="pred-vs-actual-empty"
                    className="p-3 rounded border bg-slate-50 text-xs text-slate-500"
                  >
                    Observation points unavailable.
                  </div>
                )}
              </div>

              {/* Residual versus Prediction Plot */}
              <div id="residual-vs-pred-section" className="space-y-2">
                <div className="text-xs font-semibold text-slate-800">
                  Residual versus Prediction
                </div>
                <p className="text-[11px] text-slate-500">
                  Residual defined as <code>truth - prediction</code> plotted
                  against predicted values.
                </p>
                {diagnostics.points && diagnostics.points.length > 0 ? (
                  <div className="space-y-2">
                    <div
                      id="residual-vs-pred-chart"
                      className="h-64 w-full bg-white p-2 rounded border"
                    >
                      <ResponsiveContainer width="100%" height={240}>
                        <ScatterChart
                          margin={{ top: 10, right: 30, left: 10, bottom: 20 }}
                        >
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
                            name="Residuals"
                            data={diagnostics.points}
                            fill="#dc2626"
                            isAnimationActive={false}
                          />
                        </ScatterChart>
                      </ResponsiveContainer>
                    </div>

                    {/* Accessible Table for Residual vs Prediction */}
                    <div className="overflow-x-auto max-h-40 border rounded bg-white">
                      <table
                        id="residual-vs-pred-table"
                        aria-label="Residual vs Prediction data table"
                        className="w-full text-xs text-left"
                      >
                        <thead className="border-b bg-slate-50 text-slate-600 sticky top-0">
                          <tr>
                            <th className="py-1 px-3 border-r font-semibold">
                              Row ID
                            </th>
                            <th className="py-1 px-3 border-r font-semibold">
                              Fold
                            </th>
                            <th className="py-1 px-3 border-r font-semibold">
                              Predicted Value
                            </th>
                            <th className="py-1 px-3 font-semibold">
                              Residual (Truth - Prediction)
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y text-slate-700 font-mono">
                          {diagnostics.points.map((pt: DiagnosticPoint) => (
                            <tr
                              key={pt.row_id}
                              data-row-id={pt.row_id}
                              className="hover:bg-slate-50"
                            >
                              <td className="py-1 px-3 border-r">{pt.row_id}</td>
                              <td className="py-1 px-3 border-r">{pt.fold_index}</td>
                              <td className="py-1 px-3 border-r pred-cell">
                                {formatNum(pt.prediction, 4)}
                              </td>
                              <td className="py-1 px-3 residual-cell">
                                {formatNum(pt.residual, 4)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : (
                  <div
                    id="residual-vs-pred-empty"
                    className="p-3 rounded border bg-slate-50 text-xs text-slate-500"
                  >
                    Residual points unavailable.
                  </div>
                )}
              </div>
            </div>
          ) : null}
        </div>

        {/* Validation-Only Permutation Feature Importance Section */}
        <PermutationImportanceSection importance={permImportance} />
      </CardContent>
    </Card>
  );
});
