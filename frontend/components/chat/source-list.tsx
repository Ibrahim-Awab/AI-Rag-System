"use client";

import { FileX } from "lucide-react";
import { useState } from "react";

import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import type { SourceCitation } from "@/types/api";
import { SimilarityBar } from "./similarity-bar";

/**
 * The chunks the LLM was given, numbered as in the prompt. Cited sources come
 * first and are emphasised; uncited ones are still shown — they were evidence too.
 */
export function SourceList({
  messageId,
  sources,
  highlighted,
}: {
  messageId: string;
  sources: SourceCitation[];
  highlighted: number | null;
}) {
  const [expanded, setExpanded] = useState<Set<number>>(new Set());
  const ordered = [...sources].sort((a, b) => Number(b.cited) - Number(a.cited) || a.source_number - b.source_number);

  const toggle = (n: number) =>
    setExpanded((current) => {
      const next = new Set(current);
      if (next.has(n)) next.delete(n);
      else next.add(n);
      return next;
    });

  return (
    <div className="grid gap-2 sm:grid-cols-2">
      {ordered.map((source) => {
        const isOpen = expanded.has(source.source_number) || highlighted === source.source_number;
        return (
          <div
            key={source.source_number}
            id={sourceElementId(messageId, source.source_number)}
            className={cn(
              "scroll-mt-24 space-y-2 rounded-lg border bg-card p-3 text-left transition-shadow",
              source.cited ? "border-primary/30" : "opacity-80",
              highlighted === source.source_number && "ring-2 ring-primary",
            )}
          >
            <div className="flex items-center gap-2">
              <span
                className={cn(
                  "flex size-5 shrink-0 items-center justify-center rounded-md text-[11px] font-semibold",
                  source.cited ? "bg-primary text-primary-foreground" : "bg-muted text-muted-foreground",
                )}
              >
                {source.source_number}
              </span>
              <span className="min-w-0 flex-1 truncate text-xs font-medium" title={source.label}>{source.label}</span>
              <SimilarityBar value={source.similarity} />
            </div>
            <div className="flex flex-wrap gap-1">
              {!source.cited && <Badge variant="outline" className="text-[10px]">not cited</Badge>}
              {source.document_deleted && (
                <Badge variant="outline" className="gap-1 border-warning/30 text-[10px] text-warning">
                  <FileX className="size-3" /> document deleted
                </Badge>
              )}
            </div>
            <p className={cn("text-xs leading-relaxed whitespace-pre-wrap text-muted-foreground", !isOpen && "line-clamp-3")}>
              {source.excerpt}
            </p>
            <button type="button" onClick={() => toggle(source.source_number)} className="text-xs font-medium text-primary hover:underline">
              {isOpen ? "Show less" : "Show full excerpt"}
            </button>
          </div>
        );
      })}
    </div>
  );
}

export function sourceElementId(messageId: string, n: number): string {
  return `source-${messageId}-${n}`;
}
