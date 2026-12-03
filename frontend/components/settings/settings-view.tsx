"use client";

import { AlertTriangle, Bot, Cpu, Loader2, RotateCcw, Save } from "lucide-react";
import { useMemo, useState } from "react";
import { toast } from "sonner";

import { PageHeader } from "@/components/layout/page-header";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/hooks/use-api";
import { api, ApiError, errorMessage } from "@/lib/api";
import type { RetrievalSettings } from "@/types/api";
import { SettingField, type FieldSpec } from "./setting-field";

type Key = keyof RetrievalSettings;

const CHUNKING: (FieldSpec & { key: Key })[] = [
  { key: "chunk_size", label: "Chunk size", unit: "chars", min: 100, max: 4000, step: 50,
    help: "Maximum characters per chunk. Smaller chunks are more focused; larger ones keep more context. Applies to documents processed after saving." },
  { key: "chunk_overlap", label: "Chunk overlap", unit: "chars", min: 0, max: 1000, step: 10,
    help: "Characters repeated between neighbouring chunks, so a sentence cut at a boundary still appears whole. Must be smaller than the chunk size." },
];
const RETRIEVAL: (FieldSpec & { key: Key })[] = [
  { key: "top_k", label: "Top K", unit: "chunks", min: 1, max: 20, step: 1,
    help: "How many of the most similar chunks to retrieve for each question." },
  { key: "similarity_threshold", label: "Similarity threshold", min: 0, max: 1, step: 0.01,
    help: "Minimum cosine similarity for a chunk to be used. Answers typically score 0.45–0.55, unrelated text below 0.1. If nothing passes, the LLM isn't called." },
  { key: "max_context_tokens", label: "Max context tokens", unit: "tokens", min: 500, max: 100000, step: 500,
    help: "Token budget for retrieved text in the prompt. The least relevant chunks are dropped first." },
  { key: "chat_history_turns", label: "Chat history turns", unit: "turns", min: 0, max: 20, step: 1,
    help: "Previous question/answer pairs sent with a follow-up, so the model understands references like \"what about it?\"." },
];
const ALL = [...CHUNKING, ...RETRIEVAL];

function validate(values: RetrievalSettings): Partial<Record<Key, string>> {
  const errors: Partial<Record<Key, string>> = {};
  for (const spec of ALL) {
    const v = values[spec.key];
    if (Number.isNaN(v)) errors[spec.key] = "Required";
    else if (v < spec.min || v > spec.max) errors[spec.key] = `Must be between ${spec.min} and ${spec.max}`;
  }
  if (!errors.chunk_overlap && values.chunk_overlap >= values.chunk_size) errors.chunk_overlap = "Must be smaller than the chunk size";
  return errors;
}

export function SettingsView() {
  const { data, error, loading, reload, setData } = useApi(() => api.getSettings(), []);
  // Only the user's unsaved edits live in state; the form is "server values + edits".
  // After saving or resetting, clearing the edits makes the form show the server's values.
  const [edits, setEdits] = useState<Partial<RetrievalSettings>>({});
  const [saving, setSaving] = useState(false);
  const [serverError, setServerError] = useState<string | null>(null);

  const form = useMemo<RetrievalSettings | null>(() => (data ? { ...data.retrieval, ...edits } : null), [data, edits]);
  const errors = useMemo(() => (form ? validate(form) : {}), [form]);
  const changed = useMemo(() => {
    if (!data) return {};
    return Object.fromEntries(Object.entries(edits).filter(([k, v]) => v !== data.retrieval[k as Key])) as Partial<RetrievalSettings>;
  }, [edits, data]);
  const dirty = Object.keys(changed).length > 0;
  const chunkingChanged = "chunk_size" in changed || "chunk_overlap" in changed;

  async function save() {
    setSaving(true);
    setServerError(null);
    try {
      const updated = await api.updateSettings(changed);
      setData(updated);
      setEdits({});
      toast.success("Settings saved", {
        description: chunkingChanged ? "New chunk settings apply to documents processed from now on." : undefined,
      });
    } catch (err) {
      setServerError(err instanceof ApiError ? err.message : errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  async function reset() {
    setSaving(true);
    try {
      setData(await api.resetSettings());
      setEdits({});
      setServerError(null);
      toast.success("Settings reset to defaults");
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  const renderFields = (specs: typeof ALL) =>
    specs.map((spec, i) => (
      <div key={spec.key} className="space-y-6">
        {i > 0 && <Separator />}
        <SettingField
          spec={spec}
          value={form![spec.key]}
          defaultValue={data!.defaults[spec.key]}
          error={errors[spec.key]}
          onChange={(value) => setEdits((current) => ({ ...current, [spec.key]: value }))}
        />
      </div>
    ));

  return (
    <div className="mx-auto w-full max-w-4xl space-y-6 p-4 md:p-8">
      <PageHeader
        title="Settings"
        description="Tune chunking and retrieval. Changes are saved on the server and apply immediately."
        actions={
          <>
            <Button variant="outline" onClick={() => void reset()} disabled={saving || !data}>
              <RotateCcw /> Reset to defaults
            </Button>
            <Button onClick={() => void save()} disabled={saving || !dirty || Object.keys(errors).length > 0}>
              {saving ? <Loader2 className="animate-spin" /> : <Save />} Save changes
            </Button>
          </>
        }
      />

      {error != null && !data && (
        <div className="flex items-center gap-3 rounded-lg border border-destructive/30 bg-destructive/5 p-4 text-sm text-destructive">
          <AlertTriangle className="size-4 shrink-0" />
          <span className="flex-1">{errorMessage(error)}</span>
          <Button size="sm" variant="outline" onClick={() => void reload()}>Retry</Button>
        </div>
      )}
      {serverError && (
        <div className="flex items-center gap-3 rounded-lg border border-destructive/30 bg-destructive/5 p-4 text-sm text-destructive">
          <AlertTriangle className="size-4 shrink-0" /> {serverError}
        </div>
      )}

      {loading && !form ? (
        <div className="space-y-4">{Array.from({ length: 3 }, (_, i) => <Skeleton key={i} className="h-48 w-full" />)}</div>
      ) : form && data ? (
        <>
          <Card>
            <CardHeader>
              <CardTitle>Chunking</CardTitle>
              <CardDescription>How documents are split before embedding.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">{renderFields(CHUNKING)}</CardContent>
            {chunkingChanged && (
              <CardFooter className="text-xs text-warning">
                Already-indexed documents keep their chunks until you re-process them on the Documents page.
              </CardFooter>
            )}
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Retrieval & generation</CardTitle>
              <CardDescription>How chunks are selected for each question and how much is sent to the LLM.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">{renderFields(RETRIEVAL)}</CardContent>
          </Card>

          <div className="grid gap-6 md:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2"><Cpu className="size-4" /> Embedding model</CardTitle>
                <CardDescription>Turns text into vectors (runs locally)</CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-sm">
                <InfoRow label="Model" value={<code className="text-xs">{data.embedding.model_name}</code>} />
                <InfoRow label="Status" value={<Badge variant={data.embedding.loaded ? "secondary" : "outline"}>{data.embedding.loaded ? "Loaded" : "Loading / not loaded"}</Badge>} />
                <InfoRow label="Dimensions" value={data.embedding.dimensions ?? "—"} />
                <InfoRow label="Max input" value={data.embedding.max_seq_length ? `${data.embedding.max_seq_length} tokens` : "—"} />
                <InfoRow label="Device" value={data.embedding.device.toUpperCase()} />
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2"><Bot className="size-4" /> Language model</CardTitle>
                <CardDescription>Writes answers from the retrieved context</CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-sm">
                <InfoRow label="Provider" value={<span className="capitalize">{data.llm.provider}</span>} />
                <InfoRow label="Model" value={<code className="text-xs">{data.llm.model}</code>} />
                <InfoRow
                  label="API key"
                  value={
                    data.llm.configured ? (
                      <Badge className="border-success/30 bg-success/10 text-success" variant="outline">Configured</Badge>
                    ) : (
                      <Badge className="border-warning/30 bg-warning/10 text-warning" variant="outline">Not configured</Badge>
                    )
                  }
                />
                {!data.llm.configured && (
                  <p className="pt-1 text-xs text-muted-foreground">
                    Set an API key (<code>OPENAI_API_KEY</code>, or <code>GEMINI_API_KEY</code> with <code>LLM_PROVIDER=gemini</code>) in <code>backend/.env</code> and restart the backend.
                  </p>
                )}
              </CardContent>
            </Card>
          </div>
        </>
      ) : null}
    </div>
  );
}

function InfoRow({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-4">
      <span className="text-muted-foreground">{label}</span>
      <span className="text-right">{value}</span>
    </div>
  );
}
