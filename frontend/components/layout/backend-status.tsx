"use client";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useHealth } from "@/hooks/use-health";
import { cn } from "@/lib/utils";

const LABELS: Record<string, string> = {
  database: "Database",
  vector_store: "Vector store",
  embedding_model: "Embedding model",
  llm: "LLM",
};

/** Small status line for the sidebar footer, with per-component details on hover. */
export function BackendStatus() {
  const { data, error, loading } = useHealth();

  const state = loading && !data ? "checking" : error || !data ? "offline" : data.status === "ok" ? "online" : "degraded";
  const dot = { checking: "bg-muted-foreground", offline: "bg-destructive", online: "bg-success", degraded: "bg-warning" }[state];
  const text = { checking: "Checking backend…", offline: "Backend offline", online: "Backend online", degraded: "Backend degraded" }[state];

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <div className="flex cursor-default items-center gap-2 rounded-md px-2 py-1.5 text-xs text-muted-foreground">
          <span className={cn("size-2 rounded-full", dot, state === "checking" && "animate-pulse")} />
          {text}
        </div>
      </TooltipTrigger>
      <TooltipContent side="top" align="start">
        {data ? (
          <ul className="space-y-0.5">
            {Object.entries(data.components).map(([name, status]) => (
              <li key={name}>
                {LABELS[name] ?? name}: <span className="font-medium">{status.replace("_", " ")}</span>
              </li>
            ))}
            <li className="pt-1 opacity-70">v{data.version} · {data.environment}</li>
          </ul>
        ) : (
          "Start the backend: cd backend && uvicorn app.main:app --reload"
        )}
      </TooltipContent>
    </Tooltip>
  );
}
