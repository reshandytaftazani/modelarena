import React from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  Cell,
  ReferenceLine,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import { FeatureImportanceItem, PermutationImportance } from "../../lib/types";

const MAX_CHART_FEATURES = 15;

interface PermutationImportanceSectionProps {
  importance: PermutationImportance | null;
}

const formatNum = (val: number | null | undefined, digits: number = 4): string => {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "null";
  }
  return val.toFixed(digits);
};

export const PermutationImportanceSection: React.FC<PermutationImportanceSectionProps> = React.memo(
  ({ importance }) => {
    const chartFeatures = importance ? importance.features.slice(0, MAX_CHART_FEATURES) : [];
    const totalFeatures = importance ? importance.features.length : 0;

    return (
      <div id="permutation-importance-section" className="space-y-3">
        <div className="border-b pb-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Validation-Only Permutation Feature Importance
          </h3>
          <p className="text-xs text-slate-500">
            Mean primary-metric drop on outer CV validation folds when each feature is shuffled.
          </p>
        </div>

        {!importance || totalFeatures === 0 ? (
          <div
            id="permutation-importance-unavailable"
            className="p-4 rounded border border-slate-200 bg-slate-50 text-xs text-slate-600"
          >
            Permutation feature importance unavailable for this candidate.
          </div>
        ) : (
          <div className="space-y-3">
            <div className="p-3 bg-slate-50 rounded border text-xs flex flex-wrap items-center gap-x-4 gap-y-1">
              <span>
                Partition:{" "}
                <code id="importance-partition" className="font-mono text-slate-800">
                  {importance.partition}
                </code>
              </span>
              <span>
                Metric:{" "}
                <span id="importance-metric" className="font-mono font-semibold text-slate-800">
                  {importance.metric}
                </span>
              </span>
              <span>
                Repeats:{" "}
                <span id="importance-repeats" className="font-mono text-slate-800">
                  {importance.repeats}
                </span>
              </span>
              <span>
                Seed:{" "}
                <span id="importance-seed" className="font-mono text-slate-800">
                  {importance.seed}
                </span>
              </span>
            </div>

            <div className="text-[11px] text-sky-950 bg-sky-50/70 border border-sky-200 rounded p-2.5 leading-relaxed">
              <strong>Leakage-Free Scope:</strong> Computed strictly on outer-validation folds using each fold's
              fitted preprocessor and model (holdout untouched). Positive values indicate validation score
              degradation when a feature is shuffled.
            </div>

            {totalFeatures > MAX_CHART_FEATURES && (
              <p id="importance-top-n-note" className="text-[11px] text-slate-500">
                Showing top {MAX_CHART_FEATURES} of {totalFeatures} features in the chart; all{" "}
                {totalFeatures} features are listed in the table below.
              </p>
            )}

            <div
              id="permutation-importance-chart"
              className="w-full bg-white p-2 rounded border"
              style={{
                height: `${Math.max(200, chartFeatures.length * 28 + 60)}px`,
              }}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartFeatures}
                  layout="vertical"
                  margin={{ top: 10, right: 30, left: 20, bottom: 20 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    type="number"
                    label={{
                      value: `Mean Drop (Δ ${importance.metric})`,
                      position: "insideBottom",
                      offset: -10,
                      fontSize: 11,
                    }}
                    tick={{ fontSize: 10 }}
                  />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={130}
                    tick={{ fontSize: 10 }}
                  />
                  <Tooltip
                    formatter={(value: unknown) =>
                      typeof value === "number" ? formatNum(value, 4) : String(value ?? "")
                    }
                  />
                  <ReferenceLine x={0} stroke="#64748b" />
                  <Bar
                    dataKey="mean"
                    name={`Mean Drop (${importance.metric})`}
                    fill="#2563eb"
                    isAnimationActive={false}
                  >
                    {chartFeatures.map((entry) => (
                      <Cell
                        key={entry.feature}
                        fill={entry.mean >= 0 ? "#2563eb" : "#f97316"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="overflow-x-auto max-h-56 border rounded bg-white">
              <table
                id="permutation-importance-table"
                aria-label="Permutation feature importance table"
                className="w-full text-xs text-left"
              >
                <thead className="border-b bg-slate-50 text-slate-600 sticky top-0">
                  <tr>
                    <th className="py-1.5 px-3 border-r font-semibold">Feature</th>
                    <th className="py-1.5 px-3 border-r font-semibold text-right">
                      Mean Drop (Δ {importance.metric})
                    </th>
                    <th className="py-1.5 px-3 font-semibold text-right">Std (±)</th>
                  </tr>
                </thead>
                <tbody className="divide-y text-slate-700 font-mono">
                  {importance.features.map((item: FeatureImportanceItem) => (
                    <tr
                      key={item.feature}
                      data-feature={item.feature}
                      className="hover:bg-slate-50"
                    >
                      <td className="py-1 px-3 border-r">{item.feature}</td>
                      <td className="py-1 px-3 border-r text-right importance-mean-cell">
                        {formatNum(item.mean, 4)}
                      </td>
                      <td className="py-1 px-3 text-right importance-std-cell">
                        {formatNum(item.std, 4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    );
  },
);
