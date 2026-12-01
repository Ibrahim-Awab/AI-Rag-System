"use client";

import { useCallback, useEffect, useRef, useState } from "react";

interface UseApiOptions<T> {
  /** Re-fetch every N ms. A function lets polling depend on the latest data (e.g. only while processing). */
  pollMs?: number | ((data: T | undefined) => number | undefined);
  /** Skip fetching (e.g. until an ID is known). */
  enabled?: boolean;
}

/**
 * Minimal data-fetching hook: { data, error, loading, reload, setData }.
 * Enough for this app; a larger app would use TanStack Query or SWR.
 *
 * `loading` is derived rather than set in an effect: it is true while the
 * inputs (`deps`) differ from the inputs of the last completed request.
 */
export function useApi<T>(fetcher: () => Promise<T>, deps: unknown[], options: UseApiOptions<T> = {}) {
  const { pollMs, enabled = true } = options;
  const key = JSON.stringify(deps);
  const [data, setData] = useState<T | undefined>(undefined);
  const [error, setError] = useState<unknown>(null);
  const [completedKey, setCompletedKey] = useState<string | null>(null);

  // Always call the latest fetcher, without re-running effects on every render.
  const fetcherRef = useRef(fetcher);
  useEffect(() => {
    fetcherRef.current = fetcher;
  });

  const reload = useCallback(async () => {
    try {
      const result = await fetcherRef.current();
      setData(result);
      setError(null);
      return result;
    } catch (err) {
      setError(err);
      return undefined;
    }
  }, []);

  useEffect(() => {
    if (!enabled) return;
    let current = true;
    void reload().then(() => current && setCompletedKey(key));
    return () => {
      current = false; // inputs changed before this request finished
    };
  }, [enabled, key, reload]);

  const interval = typeof pollMs === "function" ? pollMs(data) : pollMs;
  useEffect(() => {
    if (!enabled || !interval) return;
    const timer = setInterval(() => void reload(), interval);
    return () => clearInterval(timer);
  }, [enabled, interval, reload]);

  return { data, error, loading: enabled && completedKey !== key, reload, setData };
}
