import type { Transaction } from "./types";

export const PCA_COLUMNS: readonly string[] = Array.from({ length: 28 }, (_, i) => `V${i + 1}`);

/** Feature order used by the API: V1..V28, then Amount. */
export const FEATURE_COLUMNS: readonly string[] = [...PCA_COLUMNS, "Amount"];

export type FieldErrors = Record<string, string>;

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/** Returns per-field error messages. An empty object means the transaction is valid. */
export function validateTransaction(obj: Record<string, unknown>): FieldErrors {
  const errors: FieldErrors = {};
  for (const column of FEATURE_COLUMNS) {
    const value = obj[column];
    if (value === undefined || value === null || value === "") {
      errors[column] = "Required";
    } else if (!isFiniteNumber(value)) {
      errors[column] = "Must be a finite number";
    } else if (column === "Amount" && value < 0) {
      errors[column] = "Must be >= 0";
    }
  }
  return errors;
}

/** Picks exactly the 29 feature keys (dropping id, Class, ...) as numbers. */
export function toTransaction(row: Record<string, unknown>): Transaction {
  const picked: Record<string, number> = {};
  for (const column of FEATURE_COLUMNS) {
    picked[column] = Number(row[column]);
  }
  return picked as Transaction;
}
