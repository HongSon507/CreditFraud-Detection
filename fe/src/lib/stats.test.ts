import { describe, expect, it } from "vitest";

import { bucketByTime, summarize } from "./stats";
import type { HistoryRecord } from "./types";

function rec(ts: string, isFraud: boolean): HistoryRecord {
  return { id: ts + isFraud, ts, source: "batch", amount: 1, probability: 0.5, isFraud, threshold: 0.5 };
}

describe("summarize", () => {
  it("handles an empty history", () => {
    expect(summarize([])).toEqual({ total: 0, frauds: 0, fraudRate: 0 });
  });

  it("counts frauds and the rate", () => {
    const result = summarize([rec("2026-01-01T00:00:00Z", true), rec("2026-01-01T00:00:00Z", false)]);
    expect(result).toEqual({ total: 2, frauds: 1, fraudRate: 0.5 });
  });
});

describe("bucketByTime", () => {
  it("returns [] for no records", () => {
    expect(bucketByTime([])).toEqual([]);
  });

  it("buckets hourly when the span is at most 48h", () => {
    const buckets = bucketByTime([
      rec("2026-01-01T10:05:00Z", false),
      rec("2026-01-01T10:55:00Z", true),
      rec("2026-01-01T12:00:00Z", false),
      rec("2026-01-02T10:00:00Z", false),
    ]);
    expect(buckets).toEqual([
      { bucket: "2026-01-01T10", legit: 1, fraud: 1 },
      { bucket: "2026-01-01T12", legit: 1, fraud: 0 },
      { bucket: "2026-01-02T10", legit: 1, fraud: 0 },
    ]);
  });

  it("buckets daily when the span is above 48h", () => {
    const buckets = bucketByTime([
      rec("2026-01-05T10:00:00Z", true),
      rec("2026-01-01T09:00:00Z", false),
      rec("2026-01-01T23:00:00Z", false),
    ]);
    expect(buckets).toEqual([
      { bucket: "2026-01-01", legit: 2, fraud: 0 },
      { bucket: "2026-01-05", legit: 0, fraud: 1 },
    ]);
  });
});
