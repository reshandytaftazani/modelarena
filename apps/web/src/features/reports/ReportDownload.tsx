import React, { useState } from "react";
import { Download, FileArchive, CheckCircle2, AlertCircle, Loader2 } from "lucide-react";
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "../../components/ui/card";
import { Button } from "../../components/ui/button";
import { Badge } from "../../components/ui/badge";
import { Alert, AlertDescription, AlertTitle } from "../../components/ui/alert";
import { ModelArenaClient, ApiError } from "../../lib/api";

interface ReportDownloadProps {
  experimentId: string;
  finalizationState?: string | null;
  apiClient: ModelArenaClient;
  disabled?: boolean;
}

export const ReportDownload: React.FC<ReportDownloadProps> = ({
  experimentId,
  finalizationState,
  apiClient,
  disabled = false,
}) => {
  const [downloading, setDownloading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<boolean>(false);

  const isHoldoutEvaluated = finalizationState === "evaluated";
  const isStatusLoaded = finalizationState !== undefined && finalizationState !== null;

  const handleDownload = async () => {
    if (downloading || !experimentId) return;
    setDownloading(true);
    setError(null);
    setSuccess(false);

    try {
      const blob = await apiClient.downloadReport(experimentId);
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `modelarena-report-${experimentId}.zip`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      window.URL.revokeObjectURL(url);
      setSuccess(true);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(`Failed to download report (${err.code}): ${err.message}`);
      } else if (err instanceof Error) {
        setError(err.message);
      } else {
        setError("An unknown error occurred while downloading the report.");
      }
    } finally {
      setDownloading(false);
    }
  };

  return (
    <Card id="report-download-card" className="border-slate-200">
      <CardHeader>
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <FileArchive className="h-5 w-5 text-indigo-600" />
            <CardTitle className="text-base font-medium">Experiment Report Archive</CardTitle>
          </div>
          {isHoldoutEvaluated ? (
            <Badge id="report-holdout-badge" className="bg-emerald-100 text-emerald-800 border-emerald-300">
              Holdout Evaluated (Complete Report)
            </Badge>
          ) : isStatusLoaded ? (
            <Badge id="report-holdout-badge" variant="outline" className="text-slate-600 border-slate-300">
              Holdout: Not evaluated (CV-only report)
            </Badge>
          ) : (
            <Badge id="report-holdout-badge" variant="outline" className="text-slate-500 border-slate-200">
              Holdout: Status not loaded
            </Badge>
          )}
        </div>
        <CardDescription>
          Download a standalone, self-contained ZIP archive containing offline HTML, JSON manifests, loss curves, and diagnostic metrics. Generating or downloading this report never initiates finalization or training.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {error && (
          <Alert variant="destructive" id="report-download-error">
            <AlertCircle className="h-4 w-4" />
            <AlertTitle>Download Error</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {success && (
          <div id="report-download-success" className="text-xs text-emerald-700 flex items-center space-x-1.5 font-medium">
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            <span>Report ZIP downloaded successfully.</span>
          </div>
        )}

        <div className="flex items-center space-x-3">
          <Button
            id="download-report-btn"
            onClick={handleDownload}
            disabled={disabled || downloading}
            className="flex items-center space-x-2 bg-indigo-600 hover:bg-indigo-700 text-white"
          >
            {downloading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Downloading ZIP...</span>
              </>
            ) : (
              <>
                <Download className="h-4 w-4" />
                <span>Download Report (ZIP)</span>
              </>
            )}
          </Button>
          <span className="text-xs text-slate-500 font-mono">
            modelarena-report-{experimentId}.zip
          </span>
        </div>
      </CardContent>
    </Card>
  );
};
