"use client";

import { AlertTriangle, ArrowRight, Blocks, FileText, Loader2, MessageSquareText, XCircle } from "lucide-react";
import Link from "next/link";

import { UploadDropzone } from "@/components/documents/upload-dropzone";
import { PageHeader } from "@/components/layout/page-header";
import { Button } from "@/components/ui/button";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/hooks/use-api";
import { useHealth } from "@/hooks/use-health";
import { api, errorMessage } from "@/lib/api";
import { plural } from "@/lib/format";
import { RecentActivity } from "./recent-activity";
import { StatCard } from "./stat-card";

const PIPELINE = ["Upload", "Extract", "Chunk", "Embed", "Store", "Retrieve", "Answer"];

export function DashboardView() {
  const { data: stats, error, reload } = useApi(() => api.stats(), [], {
    pollMs: (s) => (s?.processing_documents ? 2000 : 15000),
  });
  const { data: health } = useHealth();
  const llmMissing = health?.components.llm === "not_configured";

  return (
    <div className="mx-auto w-full max-w-6xl space-y-6 p-4 md:p-8">
      <PageHeader
        title="Dashboard"
        description="Your document knowledge base at a glance."
        actions={
          <Button asChild>
            <Link href="/chat">
              <MessageSquareText /> Ask a question
            </Link>
          </Button>
        }
      />

      {error != null && (
        <div className="flex items-center gap-3 rounded-lg border border-destructive/30 bg-destructive/5 p-4 text-sm text-destructive">
          <AlertTriangle className="size-4 shrink-0" />
          <span className="flex-1">{errorMessage(error)}</span>
          <Button size="sm" variant="outline" onClick={() => void reload()}>Retry</Button>
        </div>
      )}
      {llmMissing && (
        <div className="flex items-start gap-3 rounded-lg border border-warning/30 bg-warning/5 p-4 text-sm">
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-warning" />
          <p>
            <span className="font-medium">LLM not configured.</span> Upload and search work, but answers need an API key (
            <code className="rounded bg-muted px-1 py-0.5 text-xs">OPENAI_API_KEY</code> or{" "}
            <code className="rounded bg-muted px-1 py-0.5 text-xs">GEMINI_API_KEY</code>) in <code className="rounded bg-muted px-1 py-0.5 text-xs">backend/.env</code>.
          </p>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard label="Documents" value={stats?.total_documents} hint={stats && `${stats.ready_documents} ready`} icon={FileText} />
        <StatCard label="Indexed chunks" value={stats?.total_chunks} hint="Searchable passages" icon={Blocks} tone="success" />
        <StatCard label="Processing" value={stats?.processing_documents} hint="In the pipeline now" icon={Loader2} tone="warning" />
        <StatCard
          label="Failed"
          value={stats?.failed_documents}
          hint={stats?.failed_documents ? "See Documents to retry" : "All good"}
          icon={XCircle}
          tone="destructive"
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardHeader>
            <CardTitle>Recent activity</CardTitle>
            <CardDescription>Latest documents and conversations</CardDescription>
            <CardAction>
              <Button variant="ghost" size="sm" asChild>
                <Link href="/documents">All documents <ArrowRight /></Link>
              </Button>
            </CardAction>
          </CardHeader>
          <CardContent>
            {stats ? (
              <RecentActivity items={stats.recent_activity} />
            ) : (
              <div className="space-y-3">{Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-10 w-full" />)}</div>
            )}
          </CardContent>
        </Card>

        <div className="space-y-6 lg:col-span-2">
          <Card>
            <CardHeader>
              <CardTitle>Quick upload</CardTitle>
              <CardDescription>Add documents to the knowledge base</CardDescription>
            </CardHeader>
            <CardContent>
              <UploadDropzone compact onUploaded={() => void reload()} />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>How it works</CardTitle>
              <CardDescription>Retrieval-Augmented Generation, step by step</CardDescription>
            </CardHeader>
            <CardContent>
              <ol className="flex flex-wrap items-center gap-1.5 text-xs">
                {PIPELINE.map((step, i) => (
                  <li key={step} className="flex items-center gap-1.5">
                    <span className="rounded-md border bg-muted/40 px-2 py-1 font-medium">{step}</span>
                    {i < PIPELINE.length - 1 && <ArrowRight className="size-3 text-muted-foreground" />}
                  </li>
                ))}
              </ol>
              {stats && (
                <p className="mt-3 text-xs text-muted-foreground">
                  {plural(stats.total_conversations, "conversation")} so far.
                </p>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
