import { afterEach, describe, expect, it, vi } from "vitest";

import { FEATURE_COLUMNS } from "./features";
import { makeId, toHistoryRecord } from "./records";
import { fetchSamples, pickRandom, toFormValues } from "./samples";

const row = Object.fromEntries(FEATURE_COLUMNS.map((c, i) => [c, i / 3]));

afterEach(() => vi.unstubAllGlobals());

describe("fetchSamples", () => {
  it("returns the sample set when the file is valid", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ legit: [row], fraud: [row] }))),
    );
    await expect(fetchSamples()).resolves.toEqual({ legit: [row], fraud: [row] });
  });

  it("returns null on 404, malformed JSON shape or network failure", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("nope", { status: 404 })));
    await expect(fetchSamples()).resolves.toBeNull();

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ legit: [{ V1: 1 }], fraud: [] }))),
    );
    await expect(fetchSamples()).resolves.toBeNull();

    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("offline")));
    await expect(fetchSamples()).resolves.toBeNull();
  });
});

describe("samples helpers", () => {
  it("pickRandom handles empty lists and the rng upper bound", () => {
    expect(pickRandom([])).toBeUndefined();
    expect(pickRandom(["a", "b", "c"], () => 0)).toBe("a");
    expect(pickRandom(["a", "b", "c"], () => 0.9999)).toBe("c");
  });

  it("toFormValues keeps full precision for all 29 fields", () => {
    const values = toFormValues({ ...row, V1: 0.12345678901234567 });
    expect(Object.keys(values)).toHaveLength(29);
    expect(Number(values.V1)).toBe(0.12345678901234567);
  });
});

describe("history records", () => {
  it("builds a record without any V1..V28 field", () => {
    const record = toHistoryRecord("single", 12.5, {
      fraud_probability: 0.9,
      is_fraud: true,
      threshold: 0.67,
    });
    expect(Object.keys(record).sort()).toEqual(
      ["amount", "id", "isFraud", "probability", "source", "threshold", "ts"].sort(),
    );
    expect(record.isFraud).toBe(true);
  });

  it("makeId returns distinct ids", () => {
    expect(makeId()).not.toBe(makeId());
  });
});
