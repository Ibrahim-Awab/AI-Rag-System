"use client";

import { ChevronLeft, ChevronRight } from "lucide-react";
import { useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/hooks/use-api";
import { api, errorMessage } from "@/lib/api";
import { plural } from "@/lib/format";
import type { DocumentItem } from "@/types/api";

const PAGE_SIZE = 10;

/** Inspect a document's chunks exactly as stored in ChromaDB, including a peek at each vector. */
export function ChunkViewerSheet({ document, onOpenChange }: { document: DocumentItem | null; onOpenChange: (open: boolean) => void }) {
  const [offset, setOffset] = useState(0);
  const { data, error, loading } = useApi(
    () => api.listChunks(document!.id, offset, PAGE_SIZE),
    [document?.id, offset],
    { enabled: !!document },
  );

  return (
    <Sheet
      open={!!document}
      onOpenChange={(open) => {
        if (!open) setOffset(0);
        onOpenChange(open);
      }}
    >
      <SheetContent className="w-full gap-0 sm:max-w-xl">
        <SheetHeader className="border-b">
          <SheetTitle className="truncate pr-8">{document?.filename}</SheetTitle>
          <SheetDescription>
            {plural(document?.chunk_count ?? 0, "chunk")} · indexed with chunk size {document?.chunk_size ?? "?"} / overlap{" "}
            {document?.chunk_overlap ?? "?"} characters
          </SheetDescription>
        </SheetHeader>

        <div className="flex-1 space-y-3 overflow-y-auto p-4">
          {loading && !data && Array.from({ length: 3 }, (_, i) => <Skeleton key={i} className="h-32 w-full" />)}
          {error != null && <p className="text-sm text-destructive">{errorMessage(error)}</p>}
          {data?.chunks.map((chunk) => (
            <article key={chunk.id} className="space-y-2 rounded-lg border bg-card p-3">
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                <Badge variant="secondary">#{chunk.chunk_index}</Badge>
                {chunk.page_number != null && <Badge variant="outline">page {chunk.page_number}</Badge>}
                {chunk.section_title && <Badge variant="outline" className="max-w-48 truncate">{chunk.section_title}</Badge>}
                <span className="ml-auto text-muted-foreground">{chunk.char_count} chars</span>
              </div>
              <p className="text-sm leading-relaxed whitespace-pre-wrap">{chunk.text}</p>
              {chunk.embedding_preview && (
                <p className="truncate font-mono text-[11px] text-muted-foreground" title="The first 8 of the vector's values">
                  {chunk.embedding_dimensions}-dim vector [{chunk.embedding_preview.map((v) => v.toFixed(3)).join(", ")}, …]
                </p>
              )}
            </article>
          ))}
        </div>

        {data && data.total > PAGE_SIZE && (
          <div className="flex items-center justify-between border-t p-3 text-sm">
            <Button variant="outline" size="sm" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>
              <ChevronLeft /> Previous
            </Button>
            <span className="text-muted-foreground">
              {offset + 1}–{Math.min(offset + PAGE_SIZE, data.total)} of {data.total}
            </span>
            <Button
              variant="outline"
              size="sm"
              disabled={offset + PAGE_SIZE >= data.total}
              onClick={() => setOffset(offset + PAGE_SIZE)}
            >
              Next <ChevronRight />
            </Button>
          </div>
        )}
      </SheetContent>
    </Sheet>
  );
}
