"use client";

import { useEffect, useState } from "react";

import { ApiError, getHealth } from "@/lib/api";

export type ApiStatus = "checking" | "online" | "no-model" | "offline";

const POLL_INTERVAL_MS = 30_000;

/** Polls /api/health and maps the outcome to a coarse status. */
export function useApiStatus(): ApiStatus {
  const [status, setStatus] = useState<ApiStatus>("checking");

  useEffect(() => {
    let cancelled = false;

    async function check(): Promise<void> {
      let next: ApiStatus;
      try {
        const health = await getHealth();
        next = health.model_loaded ? "online" : "no-model";
      } catch (error) {
        next = error instanceof ApiError && error.status === 503 ? "no-model" : "offline";
      }
      if (!cancelled) setStatus(next);
    }

    void check();
    const timer = setInterval(() => void check(), POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  return status;
}
