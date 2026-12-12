import type { HistoryRecord } from "./types";

export const HISTORY_KEY = "cfd.history.v1";
export const HISTORY_CAP = 5000;

type HistoryStorage = Pick<Storage, "getItem" | "setItem" | "removeItem">;

function isQuotaError(error: unknown): boolean {
  return (
    error instanceof Error &&
    (error.name === "QuotaExceededError" || error.name === "NS_ERROR_DOM_QUOTA_REACHED")
  );
}

/** Parses the raw stored string; corrupt or non-array JSON yields an empty history. */
export function parseHistory(raw: string | null): HistoryRecord[] {
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as HistoryRecord[]) : [];
  } catch {
    return [];
  }
}

export function loadHistory(storage: HistoryStorage): HistoryRecord[] {
  return parseHistory(storage.getItem(HISTORY_KEY));
}

/**
 * Prepends `records` (newest first), caps the list and persists it.
 * Returns the new array; the inputs are not mutated. On a quota error the older half
 * is dropped and the write is retried once.
 */
export function appendHistory(
  storage: HistoryStorage,
  records: readonly HistoryRecord[],
): HistoryRecord[] {
  const next = [...records, ...loadHistory(storage)].slice(0, HISTORY_CAP);
  try {
    storage.setItem(HISTORY_KEY, JSON.stringify(next));
    return next;
  } catch (error) {
    if (!isQuotaError(error)) throw error;
    const trimmed = next.slice(0, Math.max(1, Math.ceil(next.length / 2)));
    storage.setItem(HISTORY_KEY, JSON.stringify(trimmed));
    return trimmed;
  }
}

export function clearHistory(storage: HistoryStorage): void {
  storage.removeItem(HISTORY_KEY);
}
