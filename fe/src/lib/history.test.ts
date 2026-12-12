import { describe, expect, it } from "vitest";

import { appendHistory, clearHistory, HISTORY_CAP, HISTORY_KEY, loadHistory } from "./history";
import type { HistoryRecord } from "./types";

class MemoryStorage {
  data = new Map<string, string>();
  failNextSets = 0;
  setCalls = 0;

  getItem(key: string): string | null {
    return this.data.get(key) ?? null;
  }
  setItem(key: string, value: string): void {
    this.setCalls += 1;
    if (this.failNextSets > 0) {
      this.failNextSets -= 1;
      throw new DOMException("full", "QuotaExceededError");
    }
    this.data.set(key, value);
  }
  removeItem(key: string): void {
    this.data.delete(key);
  }
}

function record(id: number): HistoryRecord {
  return {
    id: String(id),
    ts: "2026-01-01T00:00:00.000Z",
    source: "single",
    amount: 10,
    probability: 0.1,
    isFraud: false,
    threshold: 0.5,
  };
}

describe("history", () => {
  it("returns [] for empty, corrupt or non-array storage", () => {
    const storage = new MemoryStorage();
    expect(loadHistory(storage)).toEqual([]);
    storage.data.set(HISTORY_KEY, "{not json");
    expect(loadHistory(storage)).toEqual([]);
    storage.data.set(HISTORY_KEY, '{"a":1}');
    expect(loadHistory(storage)).toEqual([]);
  });

  it("appends newest first and returns a new array without mutating inputs", () => {
    const storage = new MemoryStorage();
    appendHistory(storage, [record(1)]);
    const input = [record(3), record(2)];
    const frozen = Object.freeze([...input]);
    const result = appendHistory(storage, frozen);
    expect(result.map((r) => r.id)).toEqual(["3", "2", "1"]);
    expect(result).not.toBe(frozen);
    expect(loadHistory(storage).map((r) => r.id)).toEqual(["3", "2", "1"]);
  });

  it("caps the history at HISTORY_CAP keeping the newest", () => {
    const storage = new MemoryStorage();
    const many = Array.from({ length: HISTORY_CAP + 10 }, (_, i) => record(i));
    const result = appendHistory(storage, many);
    expect(result).toHaveLength(HISTORY_CAP);
    expect(result[0].id).toBe("0");
  });

  it("drops the older half and retries once on QuotaExceededError", () => {
    const storage = new MemoryStorage();
    appendHistory(storage, Array.from({ length: 10 }, (_, i) => record(i)));
    storage.failNextSets = 1;
    storage.setCalls = 0;
    const result = appendHistory(storage, Array.from({ length: 10 }, (_, i) => record(100 + i)));
    expect(storage.setCalls).toBe(2);
    expect(result).toHaveLength(10);
    expect(result[0].id).toBe("100");
    expect(loadHistory(storage)).toHaveLength(10);
  });

  it("rethrows when the retry also fails", () => {
    const storage = new MemoryStorage();
    storage.failNextSets = 2;
    expect(() => appendHistory(storage, [record(1)])).toThrow();
  });

  it("clearHistory removes the key", () => {
    const storage = new MemoryStorage();
    appendHistory(storage, [record(1)]);
    clearHistory(storage);
    expect(loadHistory(storage)).toEqual([]);
  });
});
