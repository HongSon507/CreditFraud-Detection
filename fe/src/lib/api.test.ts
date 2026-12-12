import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError, getHealth, predictBatch, predictOne, summarizeDetail } from "./api";
import { FEATURE_COLUMNS, toTransaction } from "./features";

const tx = toTransaction(Object.fromEntries(FEATURE_COLUMNS.map((c) => [c, 1])));

function mockFetch(status: number, body: unknown): ReturnType<typeof vi.fn> {
  const fn = vi.fn().mockResolvedValue(
    new Response(JSON.stringify(body), {
      status,
      headers: { "content-type": "application/json" },
    }),
  );
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

describe("summarizeDetail", () => {
  it("returns string details as is", () => {
    expect(summarizeDetail("Model not loaded")).toBe("Model not loaded");
  });

  it("summarizes 422 loc and msg, dropping the body prefix", () => {
    const detail = [
      { loc: ["body", "V1"], msg: "Input should be a valid number" },
      { loc: ["body", "Amount"], msg: "Input should be greater than or equal to 0" },
    ];
    expect(summarizeDetail(detail)).toBe(
      "V1: Input should be a valid number; Amount: Input should be greater than or equal to 0",
    );
  });

  it("truncates long lists", () => {
    const detail = Array.from({ length: 8 }, (_, i) => ({ loc: ["body", `V${i}`], msg: "bad" }));
    expect(summarizeDetail(detail)).toContain("and 3 more");
  });
});

describe("api calls", () => {
  it("getHealth returns the parsed body", async () => {
    const fetchMock = mockFetch(200, { status: "ok", model_loaded: true });
    await expect(getHealth()).resolves.toEqual({ status: "ok", model_loaded: true });
    expect(fetchMock.mock.calls[0][0]).toBe("/api/health");
  });

  it("predictOne posts JSON to /api/predict", async () => {
    const fetchMock = mockFetch(200, { fraud_probability: 0.9, is_fraud: true, threshold: 0.5 });
    const result = await predictOne(tx);
    expect(result.is_fraud).toBe(true);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/predict");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual(tx);
  });

  it("predictBatch wraps rows in {transactions}", async () => {
    const fetchMock = mockFetch(200, { count: 1, predictions: [] });
    await predictBatch([tx]);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ transactions: [tx] });
  });

  it("throws ApiError with status and summarized detail on 422", async () => {
    mockFetch(422, { detail: [{ loc: ["body", "V1"], msg: "bad" }] });
    await expect(predictOne(tx)).rejects.toMatchObject({
      name: "ApiError",
      status: 422,
      detail: "V1: bad",
    });
  });

  it("passes through 503 and 502 statuses", async () => {
    mockFetch(503, { detail: "Model not loaded" });
    await expect(getHealth()).rejects.toBeInstanceOf(ApiError);
    mockFetch(502, { detail: "API unreachable" });
    await expect(getHealth()).rejects.toMatchObject({ status: 502 });
  });

  it("maps a network failure to ApiError status 0", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fail")));
    await expect(getHealth()).rejects.toMatchObject({ status: 0 });
  });
});
