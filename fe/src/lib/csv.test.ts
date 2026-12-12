import { describe, expect, it } from "vitest";

import { chunk, CsvError, MAX_CSV_ROWS, parseTransactionsCsv } from "./csv";
import { FEATURE_COLUMNS } from "./features";

function csv(rows: (number | string)[][], header: string[] = [...FEATURE_COLUMNS]): string {
  return [header.join(","), ...rows.map((row) => row.join(","))].join("\n");
}

const goodRow: (number | string)[] = FEATURE_COLUMNS.map((_, i) => i + 0.5);

describe("parseTransactionsCsv", () => {
  it("parses valid rows", () => {
    const parsed = parseTransactionsCsv(csv([goodRow, goodRow]));
    expect(parsed.valid).toHaveLength(2);
    expect(parsed.invalid).toEqual([]);
    expect(parsed.actual).toEqual([null, null]);
    expect(Object.keys(parsed.valid[0])).toHaveLength(29);
  });

  it("ignores extra columns like id and keeps Class as actual", () => {
    const header = ["id", ...FEATURE_COLUMNS, "Class"];
    const parsed = parseTransactionsCsv(
      csv([[9, ...goodRow, 1], [10, ...goodRow, 0]], header),
    );
    expect(parsed.actual).toEqual([1, 0]);
    expect(Object.keys(parsed.valid[0])).not.toContain("id");
    expect(Object.keys(parsed.valid[0])).not.toContain("Class");
  });

  it("throws CsvError listing missing columns", () => {
    const header = FEATURE_COLUMNS.filter((c) => c !== "V5" && c !== "Amount");
    expect(() => parseTransactionsCsv(csv([], [...header]))).toThrow(CsvError);
    expect(() => parseTransactionsCsv(csv([], [...header]))).toThrow(/V5, Amount/);
  });

  it("collects invalid rows with 1-based numbers and reasons", () => {
    const bad = [...goodRow];
    bad[28] = -3; // Amount < 0
    const empty = [...goodRow];
    empty[0] = "";
    const parsed = parseTransactionsCsv(csv([goodRow, bad, empty]));
    expect(parsed.valid).toHaveLength(1);
    expect(parsed.invalid.map((r) => r.row)).toEqual([2, 3]);
    expect(parsed.invalid[0].reason).toContain("Amount");
    expect(parsed.invalid[1].reason).toContain("V1");
  });

  it("skips blank lines", () => {
    const parsed = parseTransactionsCsv(`${csv([goodRow])}\n\n\n`);
    expect(parsed.valid).toHaveLength(1);
  });

  it("rejects files above MAX_CSV_ROWS", () => {
    const rows = Array.from({ length: MAX_CSV_ROWS + 1 }, () => goodRow);
    expect(() => parseTransactionsCsv(csv(rows))).toThrow(/Too many rows/);
  });
});

describe("chunk", () => {
  it("splits into chunks with a smaller last chunk", () => {
    expect(chunk([1, 2, 3, 4, 5], 2)).toEqual([[1, 2], [3, 4], [5]]);
  });

  it("defaults to 1000 and handles empty input", () => {
    expect(chunk(Array.from({ length: 2500 }, (_, i) => i)).map((c) => c.length)).toEqual([
      1000, 1000, 500,
    ]);
    expect(chunk([])).toEqual([]);
  });

  it("rejects invalid sizes", () => {
    expect(() => chunk([1], 0)).toThrow(RangeError);
  });
});
