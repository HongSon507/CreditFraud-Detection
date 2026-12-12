import { ResultBadge } from "@/components/dashboard/recent-table";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { formatPercent } from "@/lib/format";
import type { Prediction } from "@/lib/types";
import { cn } from "@/lib/utils";

export function PredictionResult({ prediction }: { prediction: Prediction }) {
  const probability = Math.min(1, Math.max(0, prediction.fraud_probability));
  const threshold = Math.min(1, Math.max(0, prediction.threshold));

  return (
    <Card aria-live="polite">
      <CardHeader>
        <CardDescription>Fraud probability</CardDescription>
        <CardTitle className="flex items-center gap-3 text-3xl tabular-nums">
          <span className={prediction.is_fraud ? "text-fraud" : "text-legit"}>
            {formatPercent(probability)}
          </span>
          <ResultBadge isFraud={prediction.is_fraud} />
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-2">
        <div
          className="relative h-3 w-full rounded-full bg-muted"
          role="meter"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(probability * 100)}
          aria-label="Fraud probability versus decision threshold"
        >
          <div
            className={cn("h-full rounded-full", prediction.is_fraud ? "bg-fraud" : "bg-legit")}
            style={{ width: `${probability * 100}%` }}
          />
          <div
            className="absolute -top-1 h-5 w-0.5 bg-foreground"
            style={{ left: `${threshold * 100}%` }}
            title={`Threshold ${formatPercent(threshold)}`}
          />
        </div>
        <p className="text-xs text-muted-foreground">
          Decision threshold: {formatPercent(threshold)}. Flagged as fraud when the probability is
          at or above it.
        </p>
      </CardContent>
    </Card>
  );
}
