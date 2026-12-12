"use client";

import { useState } from "react";
import { toast } from "sonner";

import { PredictionResult } from "@/components/predict/prediction-result";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useHistory } from "@/hooks/use-history";
import { ApiError, predictOne } from "@/lib/api";
import { FEATURE_COLUMNS, toTransaction, validateTransaction, type FieldErrors } from "@/lib/features";
import { toHistoryRecord } from "@/lib/records";
import { fetchSamples, pickRandom, toFormValues, type SampleSet } from "@/lib/samples";
import type { Prediction } from "@/lib/types";

type SampleKind = "legit" | "fraud";

function emptyValues(): Record<string, string> {
  return Object.fromEntries(FEATURE_COLUMNS.map((column) => [column, ""]));
}

/** Empty string stays undefined so validation reports "Required"; otherwise parse as a number. */
function parseValues(values: Record<string, string>): Record<string, unknown> {
  return Object.fromEntries(
    FEATURE_COLUMNS.map((column) => {
      const text = values[column].trim();
      return [column, text === "" ? undefined : Number(text)];
    }),
  );
}

export function SingleForm() {
  const { append } = useHistory();
  const [values, setValues] = useState<Record<string, string>>(emptyValues);
  const [errors, setErrors] = useState<FieldErrors>({});
  const [samples, setSamples] = useState<SampleSet | null>(null);
  const [samplesMissing, setSamplesMissing] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<Prediction | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  async function loadSample(kind: SampleKind): Promise<void> {
    let available = samples;
    if (available === null) {
      available = await fetchSamples();
      if (available === null) {
        setSamplesMissing(true);
        return;
      }
      setSamples(available);
    }
    const row = pickRandom(available[kind]);
    if (!row) {
      toast.error(`No ${kind} samples available`);
      return;
    }
    setValues(toFormValues(row));
    setErrors({});
    setResult(null);
    setApiError(null);
  }

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const parsed = parseValues(values);
    const fieldErrors = validateTransaction(parsed);
    setErrors(fieldErrors);
    if (Object.keys(fieldErrors).length > 0) {
      toast.error(`Fix ${Object.keys(fieldErrors).length} invalid field(s) before submitting`);
      return;
    }

    setLoading(true);
    setApiError(null);
    try {
      const transaction = toTransaction(parsed);
      const prediction = await predictOne(transaction);
      setResult(prediction);
      append([toHistoryRecord("single", transaction.Amount, prediction)]);
    } catch (error) {
      const message = error instanceof ApiError ? error.detail : "Unexpected error";
      setResult(null);
      setApiError(message);
      toast.error(message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      {samplesMissing && (
        <Alert>
          <AlertTitle>Samples unavailable</AlertTitle>
          <AlertDescription>
            Sample data is not available (fe/public/samples.json was not found). Enter values
            manually instead.
          </AlertDescription>
        </Alert>
      )}

      <Card>
        <CardHeader>
          <CardTitle>Single transaction</CardTitle>
          <CardDescription>
            Enter raw (unscaled) values for V1..V28 and Amount, or load a sample from the test split.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={handleSubmit} noValidate className="flex flex-col gap-4">
            <div className="flex flex-wrap gap-2">
              <Button
                type="button"
                variant="outline"
                disabled={samplesMissing}
                onClick={() => void loadSample("legit")}
              >
                Load sample legit
              </Button>
              <Button
                type="button"
                variant="outline"
                disabled={samplesMissing}
                onClick={() => void loadSample("fraud")}
              >
                Load sample fraud
              </Button>
              <Button
                type="button"
                variant="ghost"
                onClick={() => {
                  setValues(emptyValues());
                  setErrors({});
                }}
              >
                Reset
              </Button>
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
              {FEATURE_COLUMNS.map((column) => (
                <div key={column} className="flex flex-col gap-1">
                  <Label htmlFor={`field-${column}`}>{column}</Label>
                  <Input
                    id={`field-${column}`}
                    type="number"
                    step="any"
                    value={values[column]}
                    aria-invalid={errors[column] ? true : undefined}
                    onChange={(event) => {
                      const next = event.target.value;
                      setValues((current) => ({ ...current, [column]: next }));
                    }}
                  />
                  {errors[column] && <span className="text-xs text-destructive">{errors[column]}</span>}
                </div>
              ))}
            </div>

            <div>
              <Button type="submit" disabled={loading}>
                {loading ? "Scoring..." : "Predict"}
              </Button>
            </div>
          </form>
        </CardContent>
      </Card>

      {apiError && (
        <Alert variant="destructive">
          <AlertTitle>Prediction failed</AlertTitle>
          <AlertDescription>{apiError}</AlertDescription>
        </Alert>
      )}
      {result && <PredictionResult prediction={result} />}
    </div>
  );
}
