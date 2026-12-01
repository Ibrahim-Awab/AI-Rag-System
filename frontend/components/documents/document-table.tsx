"use client";

import { Eye, FileSearch, MoreHorizontal, RefreshCw, Search, Trash2 } from "lucide-react";
import { useMemo, useState } from "react";
import { toast } from "sonner";

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { api, errorMessage } from "@/lib/api";
import { formatBytes, formatDateTime, plural, timeAgo } from "@/lib/format";
import { cn } from "@/lib/utils";
import type { DocumentItem, DocumentStatus, RetrievalSettings } from "@/types/api";
import { ChunkViewerSheet } from "./chunk-viewer-sheet";
import { FileIcon } from "./file-icon";
import { StatusBadge } from "./status-badge";

type Filter = "all" | DocumentStatus;
const FILTERS: Filter[] = ["all", "ready", "processing", "failed"];

interface Props {
  documents: DocumentItem[];
  currentSettings?: RetrievalSettings;
  onChanged: () => void;
}

export function DocumentTable({ documents, currentSettings, onChanged }: Props) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [viewing, setViewing] = useState<DocumentItem | null>(null);
  const [deleting, setDeleting] = useState<DocumentItem | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const counts = useMemo(() => {
    const result: Record<Filter, number> = { all: documents.length, ready: 0, processing: 0, failed: 0 };
    documents.forEach((d) => result[d.status]++);
    return result;
  }, [documents]);

  const visible = documents.filter(
    (d) => (filter === "all" || d.status === filter) && d.filename.toLowerCase().includes(query.trim().toLowerCase()),
  );

  const outdated = (d: DocumentItem) =>
    d.status === "ready" &&
    currentSettings != null &&
    d.chunk_size != null &&
    (d.chunk_size !== currentSettings.chunk_size || d.chunk_overlap !== currentSettings.chunk_overlap);

  async function reprocess(doc: DocumentItem) {
    setBusyId(doc.id);
    try {
      await api.reprocessDocument(doc.id);
      toast.success(`Re-processing ${doc.filename}`);
      onChanged();
    } catch (error) {
      toast.error(errorMessage(error));
    } finally {
      setBusyId(null);
    }
  }

  async function confirmDelete() {
    if (!deleting) return;
    const doc = deleting;
    setBusyId(doc.id);
    try {
      await api.deleteDocument(doc.id);
      toast.success(`Deleted ${doc.filename}`);
      onChanged();
    } catch (error) {
      toast.error(errorMessage(error));
    } finally {
      setBusyId(null);
      setDeleting(null);
    }
  }

  // Render helpers (plain functions, not components: a component defined inside
  // another is a new type on every render, so React would remount it on each poll).
  function renderActions(doc: DocumentItem) {
    return (
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="ghost" size="icon-sm" aria-label={`Actions for ${doc.filename}`} disabled={busyId === doc.id}>
            {busyId === doc.id ? <RefreshCw className="animate-spin" /> : <MoreHorizontal />}
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <DropdownMenuItem disabled={doc.status !== "ready"} onSelect={() => setViewing(doc)}>
            <Eye /> View chunks
          </DropdownMenuItem>
          <DropdownMenuItem disabled={doc.status === "processing"} onSelect={() => void reprocess(doc)}>
            <RefreshCw /> {doc.status === "failed" ? "Retry processing" : "Re-process"}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem variant="destructive" onSelect={() => setDeleting(doc)}>
            <Trash2 /> Delete
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    );
  }

  function renderStatus(doc: DocumentItem) {
    return (
      <div className="flex flex-col items-start gap-1">
        <StatusBadge status={doc.status} />
        {doc.status === "failed" && doc.error_message && (
          <p className="max-w-64 text-xs text-destructive">{doc.error_message}</p>
        )}
        {outdated(doc) && (
          <Tooltip>
            <TooltipTrigger asChild>
              <button type="button" onClick={() => void reprocess(doc)} className="text-xs text-warning underline-offset-2 hover:underline">
                Settings changed — re-process
              </button>
            </TooltipTrigger>
            <TooltipContent>
              Indexed with {doc.chunk_size}/{doc.chunk_overlap}; current settings are {currentSettings!.chunk_size}/
              {currentSettings!.chunk_overlap}. Re-process to apply them.
            </TooltipContent>
          </Tooltip>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap gap-1">
          {FILTERS.map((f) => (
            <Button key={f} size="sm" variant={filter === f ? "secondary" : "ghost"} onClick={() => setFilter(f)} className="capitalize">
              {f}
              <span className="ml-1 text-xs text-muted-foreground">{counts[f]}</span>
            </Button>
          ))}
        </div>
        <div className="relative sm:w-64">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search documents…" className="pl-8" aria-label="Search documents" />
        </div>
      </div>

      {visible.length === 0 ? (
        <div className="flex flex-col items-center gap-2 rounded-xl border border-dashed py-12 text-center text-sm text-muted-foreground">
          <FileSearch className="size-6" />
          {documents.length === 0 ? "No documents yet — upload one above." : "No documents match this filter."}
        </div>
      ) : (
        <>
          {/* Desktop: table */}
          <div className="hidden overflow-hidden rounded-xl border md:block">
            <Table>
              <TableHeader>
                <TableRow className="bg-muted/40 hover:bg-muted/40">
                  <TableHead className="pl-4">Name</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="text-right">Chunks</TableHead>
                  <TableHead className="text-right">Size</TableHead>
                  <TableHead>Uploaded</TableHead>
                  <TableHead className="w-12" />
                </TableRow>
              </TableHeader>
              <TableBody>
                {visible.map((doc) => (
                  <TableRow key={doc.id} className={cn(busyId === doc.id && "opacity-60")}>
                    <TableCell className="pl-4">
                      <div className="flex items-center gap-3">
                        <FileIcon type={doc.file_type} />
                        <div className="min-w-0">
                          <p className="max-w-72 truncate font-medium" title={doc.filename}>{doc.filename}</p>
                          <p className="text-xs text-muted-foreground">
                            <span className="uppercase">{doc.file_type}</span>
                            {doc.page_count != null &&
                              ` · ${plural(doc.page_count, doc.file_type === "pptx" ? "slide" : doc.file_type === "xlsx" ? "sheet" : "page")}`}
                          </p>
                        </div>
                      </div>
                    </TableCell>
                    <TableCell className="whitespace-normal">{renderStatus(doc)}</TableCell>
                    <TableCell className="text-right tabular-nums">{doc.status === "ready" ? doc.chunk_count : "—"}</TableCell>
                    <TableCell className="text-right tabular-nums text-muted-foreground">{formatBytes(doc.size_bytes)}</TableCell>
                    <TableCell className="text-muted-foreground" title={formatDateTime(doc.created_at)}>{timeAgo(doc.created_at)}</TableCell>
                    <TableCell>{renderActions(doc)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>

          {/* Mobile: cards */}
          <ul className="space-y-2 md:hidden">
            {visible.map((doc) => (
              <li key={doc.id} className="flex gap-3 rounded-xl border bg-card p-3">
                <FileIcon type={doc.file_type} />
                <div className="min-w-0 flex-1 space-y-1.5">
                  <p className="truncate font-medium">{doc.filename}</p>
                  {renderStatus(doc)}
                  <p className="text-xs text-muted-foreground">
                    {formatBytes(doc.size_bytes)} · {doc.status === "ready" ? `${plural(doc.chunk_count, "chunk")} · ` : ""}
                    {timeAgo(doc.created_at)}
                  </p>
                </div>
                {renderActions(doc)}
              </li>
            ))}
          </ul>
        </>
      )}

      <ChunkViewerSheet document={viewing} onOpenChange={(open) => !open && setViewing(null)} />

      <AlertDialog open={!!deleting} onOpenChange={(open) => !open && setDeleting(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete {deleting?.filename}?</AlertDialogTitle>
            <AlertDialogDescription>
              This removes the file, its {deleting?.chunk_count ?? 0} indexed chunks and their vectors. Past chat answers keep
              their quoted excerpts, marked as from a deleted document.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction variant="destructive" onClick={() => void confirmDelete()}>
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      {counts.processing > 0 && (
        <p className="flex items-center gap-2 text-xs text-muted-foreground">
          <Badge variant="outline" className="gap-1"><RefreshCw className="size-3 animate-spin" /> Live</Badge>
          Refreshing every 2 seconds while {counts.processing} document{counts.processing > 1 ? "s are" : " is"} processing.
        </p>
      )}
    </div>
  );
}
