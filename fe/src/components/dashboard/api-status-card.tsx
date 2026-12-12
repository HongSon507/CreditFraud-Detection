"use client";

import { useEffect, useState } from "react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError, getHealth, getModelInfo } from "@/lib/api";
import { formatDateTime, readMetric } from "@/lib/format";
import type { ModelInfo } from "@/lib/types";

type State =
  | { kind: "loading" }
  | { kind: "ready"; info: ModelInfo }
  | { kind: "no-model" }
  | { kind: "offline" }
  | { kind: "error"; message: string };

async function load(): Promise<State> {
  try {
    const health = await getHealth();
    if (!health.model_loaded) return { kind: "no-model" };
    return { kind: "ready", info: await getModelInfo() };
  } catch (error) {
    if (!(error instanceof ApiError)) return { kind: "error", message: "Unexpected error" };
    if (error.status === 503) return { kind: "no-model" };
    if (error.status === 502 || error.status === 0) return { kind: "offline" };
    return { kind: "error", message: error.detail };
  }
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between gap-3">
      <span className="text-muted-foreground">{label}</span>
      <span className="text-right font-medium tabular-nums">{value}</span>
    </div>
  );
}

function metricText(value: number | null): string {
  return value === null ? "n/a" : value.toFixed(4);
}

export function ApiStatusCard() {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    let cancelled = false;
    void load().then((next) => {
      if (!cancelled) setState(next);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <Card>
      <CardHeader>
        <CardDescription>API / Model</CardDescription>
        <CardTitle className="text-xl">
          {state.kind === "loading" && <Skeleton className="h-7 w-32" />}
          {state.kind === "ready" && <span className="text-legit">Online</span>}
          {state.kind === "no-model" && <span className="text-yellow-400">Model not loaded</span>}
          {state.kind === "offline" && <span className="text-fraud">API offline</span>}
          {state.kind === "error" && <span className="text-fraud">Error</span>}
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-1 text-xs">
        {state.kind === "loading" && <Skeleton className="h-16 w-full" />}
        {state.kind === "error" && <p className="text-muted-foreground">{state.message}</p>}
        {state.kind === "ready" && (
          <>
            <Row label="Model" value={state.info.model_name} />
            <Row label="Threshold" value={state.info.threshold.toFixed(4)} />
            <Row label="Trained" value={formatDateTime(state.info.trained_at_utc)} />
            <Row label="Test ROC-AUC" value={metricText(readMetric(state.info.test_metrics, "roc_auc"))} />
            <Row label="Test PR-AUC" value={metricText(readMetric(state.info.test_metrics, "pr_auc"))} />
          </>
        )}
      </CardContent>
    </Card>
  );
}
