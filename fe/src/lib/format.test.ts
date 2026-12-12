import { describe, expect, it } from "vitest";

import { formatAmount, formatBucketLabel, formatDateTime, formatPercent, readMetric } from "./format";

describe("format", () => {
  it("formats percentages and amounts", () => {
    expect(formatPercent(0.12345)).toBe("12.35%");
    expect(formatPercent(1, 0)).toBe("100%");
    expect(formatAmount(1234.5)).toBe("1,234.50");
  });

  it("returns the raw string for an invalid date", () => {
    expect(formatDateTime("not a date")).toBe("not a date");
    expect(formatDateTime("2026-01-01T00:00:00Z")).not.toBe("2026-01-01T00:00:00Z");
  });

  it("reads only finite numeric metrics", () => {
    expect(readMetric({ roc_auc: 0.99, bad: "x", inf: Infinity }, "roc_auc")).toBe(0.99);
    expect(readMetric({ bad: "x" }, "bad")).toBeNull();
    expect(readMetric({ inf: Infinity }, "inf")).toBeNull();
    expect(readMetric(undefined, "roc_auc")).toBeNull();
  });

  it("shortens bucket labels", () => {
    expect(formatBucketLabel("2026-01-01T10")).toBe("01-01 10:00");
    expect(formatBucketLabel("2026-01-01")).toBe("01-01");
  });
});
