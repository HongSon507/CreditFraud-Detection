import type { NextRequest } from "next/server";

// No `dynamic = "force-dynamic"` export: it is not allowed with `cacheComponents`.
// Route handlers are dynamic by default there, and API_URL is read per request.

const DEFAULT_API_URL = "http://localhost:8000";
const UPSTREAM_TIMEOUT_MS = 30_000;

// Only these upstream endpoints are reachable through the proxy.
const ALLOWED_GET = new Set(["health", "model-info"]);
const ALLOWED_POST = new Set(["predict", "predict/batch"]);

function getApiUrl(): string {
  const raw = process.env.API_URL?.trim() || DEFAULT_API_URL;
  return raw.replace(/\/+$/, "");
}

function jsonError(status: number, detail: string): Response {
  return Response.json({ detail }, { status });
}

type RouteContext = { params: Promise<{ path: string[] }> };

async function forward(
  method: "GET" | "POST",
  request: NextRequest,
  context: RouteContext,
): Promise<Response> {
  const { path } = await context.params;
  const endpoint = path.join("/");
  const allowed = method === "GET" ? ALLOWED_GET : ALLOWED_POST;
  if (!allowed.has(endpoint)) {
    return jsonError(404, "Not found");
  }

  const init: RequestInit = {
    method,
    signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
    cache: "no-store",
  };
  if (method === "POST") {
    init.body = await request.text();
    init.headers = { "content-type": "application/json" };
  }

  let upstream: Response;
  try {
    upstream = await fetch(`${getApiUrl()}/${endpoint}`, init);
  } catch {
    return jsonError(502, "API unreachable");
  }

  return new Response(await upstream.text(), {
    status: upstream.status,
    headers: {
      "content-type": upstream.headers.get("content-type") ?? "application/json",
      "cache-control": "no-store",
    },
  });
}

export function GET(request: NextRequest, context: RouteContext): Promise<Response> {
  return forward("GET", request, context);
}

export function POST(request: NextRequest, context: RouteContext): Promise<Response> {
  return forward("POST", request, context);
}
