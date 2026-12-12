import Papa from "papaparse";

import { FEATURE_COLUMNS, toTransaction, validateTransaction } from "./features";
import type { Transaction } from "./types";

export const MAX_CSV_ROWS = 10_000;
export const BATCH_CHUNK_SIZE = 1000;

export interface InvalidRow {
  /** 1-based data row number (the header is not counted). */
  row: number;
  reason: string;
}

export interface ParsedCsv {
  valid: Transaction[];
  /** Actual label per valid row from the optional `Class` column, else null. */
  actual: (0 | 1 | null)[];
  invalid: InvalidRow[];
}

export class CsvError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CsvError";
  }
}

function toActual(value: unknown): 0 | 1 | null {
  return value === 0 || value === 1 ? value : null;
}

function describeErrors(errors: Record<string, string>): string {
  return Object.entries(errors)
    .slice(0, 3)
    .map(([field, message]) => `${field}: ${message}`)
    .join("; ");
}

/** Parses CSV text into valid transactions, their optional actual labels and invalid rows. */
export function parseTransactionsCsv(text: string): ParsedCsv {
  const result = Papa.parse<Record<string, unknown>>(text, {
    header: true,
    dynamicTyping: true,
    skipEmptyLines: true,
    transformHeader: (header) => header.trim(),
  });

  const columns = result.meta.fields ?? [];
  const missing = FEATURE_COLUMNS.filter((column) => !columns.includes(column));
  if (missing.length > 0) {
    throw new CsvError(`Missing required columns: ${missing.join(", ")}`);
  }
  if (result.data.length > MAX_CSV_ROWS) {
    throw new CsvError(`Too many rows: ${result.data.length} (maximum ${MAX_CSV_ROWS})`);
  }

  const valid: Transaction[] = [];
  const actual: (0 | 1 | null)[] = [];
  const invalid: InvalidRow[] = [];

  result.data.forEach((row, index) => {
    const errors = validateTransaction(row);
    if (Object.keys(errors).length > 0) {
      invalid.push({ row: index + 1, reason: describeErrors(errors) });
      return;
    }
    valid.push(toTransaction(row));
    actual.push(toActual(row.Class));
  });

  return { valid, actual, invalid };
}

/** Splits an array into consecutive chunks of at most `size` items. */
export function chunk<T>(items: readonly T[], size: number = BATCH_CHUNK_SIZE): T[][] {
  if (!Number.isInteger(size) || size <= 0) {
    throw new RangeError("chunk size must be a positive integer");
  }
  const chunks: T[][] = [];
  for (let i = 0; i < items.length; i += size) {
    chunks.push(items.slice(i, i + size));
  }
  return chunks;
}
