"use client";

import { Files, ListFilter } from "lucide-react";

import { FileIcon } from "@/components/documents/file-icon";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { plural } from "@/lib/format";
import type { DocumentItem } from "@/types/api";

/** Restrict retrieval to some documents. Nothing selected = search all ready documents. */
export function DocumentFilter({
  documents,
  selected,
  onChange,
}: {
  documents: DocumentItem[];
  selected: string[];
  onChange: (ids: string[]) => void;
}) {
  const ready = documents.filter((d) => d.status === "ready");
  const toggle = (id: string) => onChange(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]);
  const label = selected.length === 0 ? "All documents" : `${selected.length} of ${ready.length} documents`;

  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="outline" size="sm">
          {selected.length ? <ListFilter /> : <Files />} <span className="hidden sm:inline">{label}</span>
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80 p-0">
        <div className="flex items-center justify-between border-b px-3 py-2">
          <p className="text-sm font-medium">Search in</p>
          <Button variant="ghost" size="xs" onClick={() => onChange([])} disabled={selected.length === 0}>
            All documents
          </Button>
        </div>
        {ready.length === 0 ? (
          <p className="p-4 text-sm text-muted-foreground">No ready documents yet.</p>
        ) : (
          <ul className="max-h-72 overflow-y-auto p-1">
            {ready.map((doc) => (
              <li key={doc.id}>
                <label className="flex cursor-pointer items-center gap-3 rounded-md px-2 py-2 hover:bg-muted">
                  <Checkbox checked={selected.includes(doc.id)} onCheckedChange={() => toggle(doc.id)} />
                  <FileIcon type={doc.file_type} className="size-7" />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-sm">{doc.filename}</span>
                    <span className="block text-xs text-muted-foreground">{plural(doc.chunk_count, "chunk")}</span>
                  </span>
                </label>
              </li>
            ))}
          </ul>
        )}
      </PopoverContent>
    </Popover>
  );
}
