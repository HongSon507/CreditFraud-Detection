import { describe, expect, it } from "vitest";

import { FEATURE_COLUMNS, toTransaction, validateTransaction } from "./features";

function validRow(): Record<string, unknown> {
  return Object.fromEntries(FEATURE_COLUMNS.map((column, i) => [column, i * 0.1]));
}

describe("FEATURE_COLUMNS", () => {
  it("lists V1..V28 followed by Amount", () => {
    expect(FEATURE_COLUMNS).toHaveLength(29);
    expect(FEATURE_COLUMNS[0]).toBe("V1");
    expect(FEATURE_COLUMNS[27]).toBe("V28");
    expect(FEATURE_COLUMNS[28]).toBe("Amount");
  });
});

describe("validateTransaction", () => {
  it("accepts a complete valid transaction", () => {
    expect(validateTransaction(validRow())).toEqual({});
  });

  it("reports missing and non-finite fields", () => {
    const row = { ...validRow(), V1: undefined, V2: Number.NaN, V3: Infinity, V4: "x" };
    const errors = validateTransaction(row);
    expect(errors.V1).toBe("Required");
    expect(errors.V2).toBeDefined();
    expect(errors.V3).toBeDefined();
    expect(errors.V4).toBeDefined();
    expect(Object.keys(errors)).toHaveLength(4);
  });

  it("rejects a negative Amount but allows negative V values", () => {
    expect(validateTransaction({ ...validRow(), Amount: -1 }).Amount).toBe("Must be >= 0");
    expect(validateTransaction({ ...validRow(), V1: -5 })).toEqual({});
  });
});

describe("toTransaction", () => {
  it("picks exactly the 29 feature keys", () => {
    const tx = toTransaction({ ...validRow(), id: 7, Class: 1, extra: "x" });
    expect(Object.keys(tx)).toEqual([...FEATURE_COLUMNS]);
  });
});
