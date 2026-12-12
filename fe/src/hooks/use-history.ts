"use client";

import { useCallback, useSyncExternalStore } from "react";
import { toast } from "sonner";

import { appendHistory, clearHistory, HISTORY_KEY, parseHistory } from "@/lib/history";
import type { HistoryRecord } from "@/lib/types";

// Constant snapshot used on the server and for an empty store (keeps hydration stable).
const EMPTY_HISTORY: HistoryRecord[] = [];

const listeners = new Set<() => void>();
let cachedRaw: string | null = null;
let cachedValue: HistoryRecord[] = EMPTY_HISTORY;

function readRaw(): string | null {
  try {
    return window.localStorage.getItem(HISTORY_KEY);
  } catch {
    return null; // storage blocked (e.g. private mode)
  }
}

function getSnapshot(): HistoryRecord[] {
  const raw = readRaw();
  if (raw !== cachedRaw) {
    cachedRaw = raw;
    cachedValue = raw === null ? EMPTY_HISTORY : parseHistory(raw);
  }
  return cachedValue;
}

function getServerSnapshot(): HistoryRecord[] {
  return EMPTY_HISTORY;
}

function notify(): void {
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  const onStorage = (event: StorageEvent) => {
    if (event.key === null || event.key === HISTORY_KEY) listener();
  };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
  };
}

export interface UseHistory {
  records: HistoryRecord[];
  append: (records: readonly HistoryRecord[]) => void;
  clear: () => void;
}

/** Scored-transaction history persisted in localStorage and shared across tabs. */
export function useHistory(): UseHistory {
  const records = useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);

  const append = useCallback((newRecords: readonly HistoryRecord[]) => {
    try {
      appendHistory(window.localStorage, newRecords);
    } catch {
      toast.error("Could not save history in this browser");
    }
    notify();
  }, []);

  const clear = useCallback(() => {
    try {
      clearHistory(window.localStorage);
    } catch {
      toast.error("Could not clear history in this browser");
    }
    notify();
  }, []);

  return { records, append, clear };
}
