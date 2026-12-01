"use client";

import { api } from "@/lib/api";
import type { DocumentItem } from "@/types/api";
import { useApi } from "./use-api";

/** Document list that polls every 2 s while any document is still processing, and stops when none are. */
export function useDocuments() {
  return useApi<DocumentItem[]>(() => api.listDocuments(), [], {
    pollMs: (docs) => (docs?.some((d) => d.status === "processing") ? 2000 : undefined),
  });
}
