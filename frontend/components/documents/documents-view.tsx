"use client";

import { AlertTriangle, RefreshCw } from "lucide-react";

import { PageHeader } from "@/components/layout/page-header";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/hooks/use-api";
import { useDocuments } from "@/hooks/use-documents";
import { api, errorMessage } from "@/lib/api";
import { DocumentTable } from "./document-table";
import { UploadDropzone } from "./upload-dropzone";

export function DocumentsView() {
  const { data: documents, error, loading, reload } = useDocuments();
  const { data: settings } = useApi(() => api.getSettings(), []);

  return (
    <div className="mx-auto w-full max-w-6xl space-y-6 p-4 md:p-8">
      <PageHeader
        title="Documents"
        description="Upload files to index them. Each document is extracted, chunked, embedded and stored for search."
        actions={
          <Button variant="outline" size="sm" onClick={() => void reload()}>
            <RefreshCw /> Refresh
          </Button>
        }
      />

      <Card>
        <CardHeader>
          <CardTitle>Upload</CardTitle>
          <CardDescription>Multiple files at once are fine — each one is processed in the background.</CardDescription>
        </CardHeader>
        <CardContent>
          <UploadDropzone onUploaded={() => void reload()} />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Library</CardTitle>
          <CardDescription>
            {documents ? `${documents.length} document${documents.length === 1 ? "" : "s"}` : "Loading…"}
          </CardDescription>
        </CardHeader>
        <CardContent>
          {error != null && !documents ? (
            <div className="flex items-center gap-3 rounded-lg border border-destructive/30 bg-destructive/5 p-4 text-sm text-destructive">
              <AlertTriangle className="size-4 shrink-0" />
              <span className="flex-1">{errorMessage(error)}</span>
              <Button size="sm" variant="outline" onClick={() => void reload()}>Retry</Button>
            </div>
          ) : loading && !documents ? (
            <div className="space-y-2">
              {Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-14 w-full" />)}
            </div>
          ) : (
            <DocumentTable documents={documents ?? []} currentSettings={settings?.retrieval} onChanged={() => void reload()} />
          )}
        </CardContent>
      </Card>
    </div>
  );
}
