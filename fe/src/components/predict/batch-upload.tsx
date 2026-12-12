"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";

import { ResultBadge } from "@/components/dashboard/recent-table";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useHistory } from "@/hooks/use-history";
import { ApiError, predictBatch } from "@/lib/api";
import { chunk, CsvError, parseTransactionsCsv, type InvalidRow } from "@/lib/csv";
import { formatAmount, formatPercent } from "@/lib/format";
import { toHistoryRecord } from "@/lib/records";
import type { Prediction, Transaction } from "@/lib/types";

const TABLE_ROW_LIMIT = 200;
const INVALID_LIST_LIMIT = 20;

interface BatchResult {
  fileName: string;
  transactions: Transaction[];
  actual: (0 | 1 | null)[];
  predictions: Prediction[];
  invalid: InvalidRow[];
  /** Set when scoring stopped early; the results above are partial. */
  stoppedAt: string | null;
}

function ActualCell({ label }: { label: 0 | 1 | null }) {
  if (label === null) return <span className="text-muted-foreground">-</span>;
  return label === 1 ? (
    <Badge variant="outline" className="text-fraud">Fraud</Badge>
  ) : (
    <Badge variant="outline" className="text-legit">Legit</Badge>
  );
}

export function BatchUpload() {
  const { append } = useHistory();
  const [sampleCsvAvailable, setSampleCsvAvailable] = useState(false);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BatchResult | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/samples.csv", { method: "HEAD", cache: "no-store" })
      .then((response) => {
        if (!cancelled) setSampleCsvAvailable(response.ok);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  async function handleFile(event: React.ChangeEvent<HTMLInputElement>): Promise<void> {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) return;

    setError(null);
    setResult(null);
    setProgress(null);
    setBusy(true);
    try {
      const parsed = parseTransactionsCsv(await file.text());
      if (parsed.valid.length === 0) {
        setError("No valid rows found in the CSV file.");
        setResult({
          fileName: file.name, transactions: [], actual: [], predictions: [],
          invalid: parsed.invalid, stoppedAt: null,
        });
        return;
      }
      await scoreInChunks(file.name, parsed.valid, parsed.actual, parsed.invalid);
    } catch (caught) {
      setError(caught instanceof CsvError ? caught.message : "Could not read the CSV file.");
    } finally {
      setBusy(false);
      setProgress(null);
      input.value = ""; // allow selecting the same file again
    }
  }

  async function scoreInChunks(
    fileName: string,
    transactions: Transaction[],
    actual: (0 | 1 | null)[],
    invalid: InvalidRow[],
  ): Promise<void> {
    const chunks = chunk(transactions);
    const predictions: Prediction[] = [];
    let stoppedAt: string | null = null;

    for (let index = 0; index < chunks.length; index += 1) {
      setProgress({ done: index, total: chunks.length });
      try {
        const response = await predictBatch(chunks[index]);
        if (response.predictions.length !== chunks[index].length) {
          throw new ApiError(500, "API returned an unexpected number of predictions");
        }
        predictions.push(...response.predictions);
      } catch (caught) {
        const detail = caught instanceof ApiError ? caught.detail : "Unexpected error";
        stoppedAt = `Stopped at chunk ${index + 1}/${chunks.length}: ${detail}`;
        toast.error(stoppedAt);
        break;
      }
    }

    setResult({ fileName, transactions, actual, predictions, invalid, stoppedAt });
    if (predictions.length > 0) {
      const ts = new Date().toISOString();
      // One append call for the whole file keeps the history write (and re-render) single.
      append(predictions.map((prediction, i) => toHistoryRecord("batch", transactions[i].Amount, prediction, ts)));
      if (stoppedAt === null) toast.success(`Scored ${predictions.length} transactions`);
    }
  }

  const frauds = result?.predictions.filter((prediction) => prediction.is_fraud).length ?? 0;
  const hasActual = result?.actual.some((label) => label !== null) ?? false;

  return (
    <div className="flex flex-col gap-4">
      <Card>
        <CardHeader>
          <CardTitle>Batch scoring (CSV)</CardTitle>
          <CardDescription>
            The CSV needs columns V1..V28 and Amount. Extra columns such as id are ignored; a Class
            column is shown as the actual label. Maximum 10,000 rows.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          <div className="flex max-w-sm flex-col gap-1">
            <Label htmlFor="csv-file">CSV file</Label>
            <Input id="csv-file" type="file" accept=".csv,text/csv" disabled={busy} onChange={handleFile} />
          </div>
          {sampleCsvAvailable && (
            <a href="/samples.csv" download className="text-sm text-primary underline-offset-4 hover:underline">
              Download sample CSV
            </a>
          )}
          {progress && (
            <p className="text-sm text-muted-foreground" role="status">
              Scoring chunk {Math.min(progress.done + 1, progress.total)}/{progress.total}...
            </p>
          )}
        </CardContent>
      </Card>

      {error && (
        <Alert variant="destructive">
          <AlertTitle>Could not process file</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {result?.stoppedAt && (
        <Alert variant="destructive">
          <AlertTitle>Scoring stopped early</AlertTitle>
          <AlertDescription>
            {result.stoppedAt}. Showing partial results ({result.predictions.length} of{" "}
            {result.transactions.length} rows).
          </AlertDescription>
        </Alert>
      )}

      {result && (
        <Card>
          <CardHeader>
            <CardTitle>Results: {result.fileName}</CardTitle>
            <CardDescription>
              Scored {result.predictions.length} rows, {frauds} flagged as fraud
              {result.predictions.length > 0 && ` (${formatPercent(frauds / result.predictions.length)})`}
              . Invalid rows: {result.invalid.length}.
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            {result.invalid.length > 0 && (
              <div className="rounded-lg border border-border p-3 text-sm">
                <p className="mb-1 font-medium">Invalid rows (skipped)</p>
                <ul className="max-h-40 space-y-0.5 overflow-auto text-xs text-muted-foreground">
                  {result.invalid.slice(0, INVALID_LIST_LIMIT).map((row) => (
                    <li key={row.row}>Row {row.row}: {row.reason}</li>
                  ))}
                  {result.invalid.length > INVALID_LIST_LIMIT && (
                    <li>and {result.invalid.length - INVALID_LIST_LIMIT} more</li>
                  )}
                </ul>
              </div>
            )}

            {result.predictions.length > 0 && (
              <>
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>#</TableHead>
                      <TableHead className="text-right">Amount</TableHead>
                      <TableHead className="text-right">Probability</TableHead>
                      <TableHead>Predicted</TableHead>
                      {hasActual && <TableHead>Actual</TableHead>}
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {result.predictions.slice(0, TABLE_ROW_LIMIT).map((prediction, i) => (
                      <TableRow key={i}>
                        <TableCell>{i + 1}</TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatAmount(result.transactions[i].Amount)}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {formatPercent(prediction.fraud_probability)}
                        </TableCell>
                        <TableCell><ResultBadge isFraud={prediction.is_fraud} /></TableCell>
                        {hasActual && <TableCell><ActualCell label={result.actual[i]} /></TableCell>}
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
                {result.predictions.length > TABLE_ROW_LIMIT && (
                  <p className="text-xs text-muted-foreground">
                    Showing the first {TABLE_ROW_LIMIT} of {result.predictions.length} rows.
                  </p>
                )}
              </>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
