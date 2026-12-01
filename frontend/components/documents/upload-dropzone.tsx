"use client";

import { CheckCircle2, CloudUpload, Loader2, X, XCircle } from "lucide-react";
import { useCallback, useState } from "react";
import { useDropzone, type FileRejection } from "react-dropzone";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { api, errorMessage, MAX_UPLOAD_MB, SUPPORTED_EXTENSIONS } from "@/lib/api";
import { fileExtension, formatBytes } from "@/lib/format";
import { cn } from "@/lib/utils";
import type { DocumentItem } from "@/types/api";

interface UploadItem {
  key: string;
  name: string;
  size: number;
  progress: number;
  state: "uploading" | "done" | "error";
  error?: string;
}

const ACCEPT = {
  "application/pdf": [".pdf"],
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [".docx"],
  "application/vnd.openxmlformats-officedocument.presentationml.presentation": [".pptx"],
  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": [".xlsx"],
  "text/plain": [".txt"],
};

/**
 * Drag-and-drop upload. Each file is its own request (in parallel), so each
 * gets its own progress bar and error. Client-side checks only give instant
 * feedback — the backend validates everything again (Phase 1).
 */
export function UploadDropzone({ onUploaded, compact = false }: { onUploaded?: (doc: DocumentItem) => void; compact?: boolean }) {
  const [items, setItems] = useState<UploadItem[]>([]);

  const update = (key: string, patch: Partial<UploadItem>) =>
    setItems((current) => current.map((item) => (item.key === key ? { ...item, ...patch } : item)));

  const uploadOne = useCallback(
    async (file: File) => {
      const key = `${file.name}-${file.size}-${Date.now()}-${Math.random()}`;
      setItems((current) => [{ key, name: file.name, size: file.size, progress: 0, state: "uploading" }, ...current]);
      try {
        const doc = await api.uploadDocument(file, (progress) => update(key, { progress }));
        update(key, { state: "done", progress: 100 });
        onUploaded?.(doc);
        // Finished rows disappear after a moment; errors stay until dismissed.
        setTimeout(() => setItems((current) => current.filter((item) => item.key !== key)), 4000);
      } catch (error) {
        update(key, { state: "error", error: errorMessage(error) });
      }
    },
    [onUploaded],
  );

  const onDrop = useCallback(
    (accepted: File[], rejected: FileRejection[]) => {
      for (const { file } of rejected) {
        const ext = fileExtension(file.name);
        const reason =
          file.size > MAX_UPLOAD_MB * 1024 * 1024
            ? `larger than ${MAX_UPLOAD_MB} MB`
            : [".doc", ".ppt", ".xls"].includes(ext)
              ? `${ext} isn't supported — save it as ${ext}x`
              : "unsupported file type";
        toast.error(`${file.name}: ${reason}`);
      }
      accepted.forEach((file) => void uploadOne(file));
    },
    [uploadOne],
  );

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    onDrop,
    accept: ACCEPT,
    maxSize: MAX_UPLOAD_MB * 1024 * 1024,
    noClick: true, // the "Browse files" button opens the picker; keeps text selectable
  });

  return (
    <div className="space-y-3">
      <div
        {...getRootProps()}
        className={cn(
          "flex flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed text-center transition-colors",
          compact ? "px-4 py-6" : "px-6 py-10",
          isDragActive ? "border-primary bg-primary/5" : "border-border bg-muted/20 hover:border-primary/40",
        )}
      >
        <input {...getInputProps()} aria-label="Upload documents" />
        <span className="flex size-11 items-center justify-center rounded-full bg-primary/10 text-primary">
          <CloudUpload className="size-5" />
        </span>
        <div className="space-y-1">
          <p className="text-sm font-medium">{isDragActive ? "Drop to upload" : "Drag & drop documents here"}</p>
          <p className="text-xs text-muted-foreground">
            {SUPPORTED_EXTENSIONS.map((e) => e.slice(1).toUpperCase()).join(", ")} · up to {MAX_UPLOAD_MB} MB each
          </p>
        </div>
        <Button type="button" variant="outline" size="sm" onClick={open}>
          Browse files
        </Button>
      </div>

      {items.length > 0 && (
        <ul className="space-y-2">
          {items.map((item) => (
            <li key={item.key} className="flex items-center gap-3 rounded-lg border bg-card px-3 py-2 text-sm">
              {item.state === "uploading" && <Loader2 className="size-4 shrink-0 animate-spin text-muted-foreground" />}
              {item.state === "done" && <CheckCircle2 className="size-4 shrink-0 text-success" />}
              {item.state === "error" && <XCircle className="size-4 shrink-0 text-destructive" />}
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="truncate font-medium">{item.name}</span>
                  <span className="shrink-0 text-xs text-muted-foreground">{formatBytes(item.size)}</span>
                </div>
                {item.state === "uploading" && <Progress value={item.progress} className="h-1" />}
                {item.state === "done" && <p className="text-xs text-muted-foreground">Uploaded — processing started</p>}
                {item.state === "error" && <p className="text-xs text-destructive">{item.error}</p>}
              </div>
              {item.state === "error" && (
                <Button
                  variant="ghost"
                  size="icon-xs"
                  aria-label="Dismiss"
                  onClick={() => setItems((current) => current.filter((i) => i.key !== item.key))}
                >
                  <X />
                </Button>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
