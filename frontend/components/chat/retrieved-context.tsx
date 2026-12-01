"use client";

import { ChevronDown, ScanSearch } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";
import type { RetrievalInfo } from "@/types/api";
import { SimilarityBar } from "./similarity-bar";

/** Everything retrieval did for this answer — including the chunks the threshold rejected. */
export function RetrievedContext({ retrieval }: { retrieval: RetrievalInfo }) {
  return (
    <Collapsible className="rounded-lg border bg-muted/20">
      <CollapsibleTrigger className="group flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium text-muted-foreground hover:text-foreground">
        <ScanSearch className="size-3.5" />
        Retrieved context · {retrieval.candidates_above_threshold} of {retrieval.candidates_found} chunks passed the{" "}
        {retrieval.similarity_threshold.toFixed(2)} threshold
        <ChevronDown className="ml-auto size-3.5 transition-transform group-data-[state=open]:rotate-180" />
      </CollapsibleTrigger>
      <CollapsibleContent className="space-y-3 border-t px-3 py-3">
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs sm:grid-cols-4">
          <Stat label="Top K" value={retrieval.top_k} />
          <Stat label="Threshold" value={retrieval.similarity_threshold.toFixed(2)} />
          <Stat label="Context tokens" value={retrieval.context_tokens} />
          <Stat label="LLM called" value={retrieval.llm_called ? "yes" : "no"} />
        </dl>
        <p className="text-xs text-muted-foreground">
          Searched for: <span className="text-foreground">&ldquo;{retrieval.retrieval_query}&rdquo;</span>
        </p>
        <ul className="space-y-2">
          {retrieval.candidates.map((c, i) => (
            <li key={c.chunk_id} className={cn("rounded-md border bg-card p-2.5", !c.above_threshold && "opacity-60")}>
              <div className="mb-1 flex flex-wrap items-center gap-2 text-xs">
                <span className="font-medium text-muted-foreground">#{i + 1}</span>
                <span className="min-w-0 flex-1 truncate font-medium">
                  {c.filename}
                  {c.page_number != null && <span className="text-muted-foreground"> · page {c.page_number}</span>}
                  {c.section_title && <span className="text-muted-foreground"> · {c.section_title}</span>}
                </span>
                <SimilarityBar value={c.similarity} passed={c.above_threshold} />
                <Badge variant={c.above_threshold ? "secondary" : "outline"} className="text-[10px]">
                  {c.above_threshold ? "used" : "below threshold"}
                </Badge>
              </div>
              <p className="line-clamp-2 text-xs text-muted-foreground">{c.text}</p>
            </li>
          ))}
        </ul>
      </CollapsibleContent>
    </Collapsible>
  );
}

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div>
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="font-medium tabular-nums">{value}</dd>
    </div>
  );
}
