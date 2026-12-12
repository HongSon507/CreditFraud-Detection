"use client";

import Link from "next/link";
import { useMemo } from "react";

import { ApiStatusCard } from "@/components/dashboard/api-status-card";
import { FraudChart } from "@/components/dashboard/fraud-chart";
import { RecentTable } from "@/components/dashboard/recent-table";
import { StatCard } from "@/components/dashboard/stat-card";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { useHistory } from "@/hooks/use-history";
import { formatPercent } from "@/lib/format";
import { bucketByTime, summarize } from "@/lib/stats";

export default function DashboardPage() {
  const { records, clear } = useHistory();
  const summary = useMemo(() => summarize(records), [records]);
  const buckets = useMemo(() => bucketByTime(records), [records]);

  function handleClear(): void {
    if (window.confirm("Clear all prediction history stored in this browser?")) clear();
  }

  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-6">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Dashboard</h1>
          <p className="text-sm text-muted-foreground">
            Predictions scored from this browser. History never leaves your device.
          </p>
        </div>
        <Button variant="outline" onClick={handleClear} disabled={records.length === 0}>
          Clear history
        </Button>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard title="Total scored" value={summary.total.toLocaleString("en-US")} />
        <StatCard
          title="Frauds detected"
          value={summary.frauds.toLocaleString("en-US")}
          valueClassName="text-fraud"
        />
        <StatCard title="Fraud rate" value={formatPercent(summary.fraudRate)} />
        <ApiStatusCard />
      </div>

      <Alert>
        <AlertTitle>About the fraud rate</AlertTitle>
        <AlertDescription>
          The 2023 dataset is artificially balanced 50/50, so the fraud rate here does not reflect
          real-world fraud prevalence.
        </AlertDescription>
      </Alert>

      {records.length === 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>No predictions yet</CardTitle>
            <CardDescription>Score a transaction to see statistics here.</CardDescription>
          </CardHeader>
          <CardContent>
            <Link href="/predict" className={buttonVariants()}>
              Go to Predict
            </Link>
          </CardContent>
        </Card>
      ) : (
        <>
          <FraudChart buckets={buckets} />
          <RecentTable records={records} />
        </>
      )}
    </div>
  );
}
