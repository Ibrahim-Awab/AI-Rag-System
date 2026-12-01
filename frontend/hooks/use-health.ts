"use client";

import { api } from "@/lib/api";
import { useApi } from "./use-api";

/** Backend health, re-checked every 15 s (it's cheap: no model loading, no LLM call). */
export function useHealth() {
  return useApi(() => api.health(), [], { pollMs: 15000 });
}
