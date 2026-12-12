import type { HistoryRecord, Prediction } from "./types";

/** Unique id; falls back when crypto.randomUUID is unavailable (non-secure contexts). */
export function makeId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

/** Builds a history record. Only the amount is kept from the transaction (never V1..V28). */
export function toHistoryRecord(
  source: HistoryRecord["source"],
  amount: number,
  prediction: Prediction,
  ts: string = new Date().toISOString(),
): HistoryRecord {
  return {
    id: makeId(),
    ts,
    source,
    amount,
    probability: prediction.fraud_probability,
    isFraud: prediction.is_fraud,
    threshold: prediction.threshold,
  };
}
