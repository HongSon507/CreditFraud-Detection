import type { BatchResponse, Health, ModelInfo, Prediction, Transaction } from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

const MAX_DETAIL_ITEMS = 5;

interface ValidationItem {
  loc?: unknown[];
  msg?: string;
}

/** Turns FastAPI's `detail` (string or 422 list of {loc, msg}) into one readable line. */
export function summarizeDetail(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (!Array.isArray(detail) || detail.length === 0) return "Request failed";

  const items = (detail as ValidationItem[]).slice(0, MAX_DETAIL_ITEMS).map((item) => {
    const where = (item.loc ?? []).filter((part) => part !== "body").join(".");
    const msg = item.msg ?? "invalid value";
    return where ? `${where}: ${msg}` : msg;
  });
  const extra = detail.length - items.length;
  return extra > 0 ? `${items.join("; ")}; and ${extra} more` : items.join("; ");
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(0, "Network error: cannot reach the frontend server");
  }

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    // Non-JSON body: fall through to the generic message below.
  }

  if (!response.ok) {
    const detail = (body as { detail?: unknown } | null)?.detail;
    throw new ApiError(response.status, summarizeDetail(detail ?? `HTTP ${response.status}`));
  }
  return body as T;
}

function postJson<T>(path: string, payload: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function getHealth(): Promise<Health> {
  return request<Health>("/api/health", { cache: "no-store" });
}

export function getModelInfo(): Promise<ModelInfo> {
  return request<ModelInfo>("/api/model-info", { cache: "no-store" });
}

export function predictOne(transaction: Transaction): Promise<Prediction> {
  return postJson<Prediction>("/api/predict", transaction);
}

export function predictBatch(transactions: Transaction[]): Promise<BatchResponse> {
  return postJson<BatchResponse>("/api/predict/batch", { transactions });
}
