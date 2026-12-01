import { similarityPercent } from "@/lib/format";
import { cn } from "@/lib/utils";

/** Cosine similarity as a small bar + number; `passed` colours it by the threshold verdict. */
export function SimilarityBar({ value, passed = true, className }: { value: number; passed?: boolean; className?: string }) {
  return (
    <span className={cn("inline-flex items-center gap-1.5", className)} title={`Cosine similarity ${value.toFixed(4)}`}>
      <span className="h-1.5 w-14 overflow-hidden rounded-full bg-muted">
        <span
          className={cn("block h-full rounded-full", passed ? "bg-primary" : "bg-muted-foreground/40")}
          style={{ width: `${similarityPercent(value)}%` }}
        />
      </span>
      <span className="text-xs text-muted-foreground tabular-nums">{value.toFixed(2)}</span>
    </span>
  );
}
