"use client";

import { AlertTriangle, Bot, Check, Copy, Loader2, RotateCcw, User } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import type { Message } from "@/types/api";
import { MarkdownAnswer } from "./markdown-answer";
import { RetrievedContext } from "./retrieved-context";
import { SourceList, sourceElementId } from "./source-list";

export function UserMessage({
  message,
  canRetry,
  retrying,
  onRetry,
}: {
  message: Pick<Message, "content" | "error">;
  canRetry?: boolean;
  retrying?: boolean;
  onRetry?: () => void;
}) {
  return (
    <div className="flex justify-end gap-3">
      <div className="flex max-w-[85%] flex-col items-end gap-1.5">
        <div className="rounded-2xl rounded-tr-sm bg-primary px-4 py-2.5 text-sm whitespace-pre-wrap text-primary-foreground">
          {message.content}
        </div>
        {message.error && (
          <div className="flex items-center gap-2 text-xs text-destructive">
            <AlertTriangle className="size-3.5 shrink-0" />
            <span>{message.error}</span>
            {canRetry && (
              <Button variant="outline" size="xs" onClick={onRetry} disabled={retrying}>
                {retrying ? <Loader2 className="animate-spin" /> : <RotateCcw />} Retry
              </Button>
            )}
          </div>
        )}
      </div>
      <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-muted">
        <User className="size-4" />
      </span>
    </div>
  );
}

export function AssistantMessage({ message }: { message: Message }) {
  const [highlighted, setHighlighted] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  const retrieval = message.retrieval;
  const notFound = retrieval && !retrieval.llm_called;
  const best = retrieval?.candidates[0]?.similarity;

  function showSource(n: number) {
    setHighlighted(n);
    document.getElementById(sourceElementId(message.id, n))?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    setTimeout(() => setHighlighted((current) => (current === n ? null : current)), 2500);
  }

  async function copy() {
    await navigator.clipboard.writeText(message.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  return (
    <div className="flex gap-3">
      <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-primary/10 text-primary">
        <Bot className="size-4" />
      </span>
      <div className="min-w-0 flex-1 space-y-3">
        <div className="rounded-2xl rounded-tl-sm border bg-card px-4 py-3 shadow-xs">
          <MarkdownAnswer
            content={message.content}
            sourceNumbers={message.sources.map((s) => s.source_number)}
            onCitationClick={showSource}
          />
          {notFound && (
            <p className="mt-2 text-xs text-muted-foreground">
              No passage reached the similarity threshold
              {best !== undefined && ` (best match: ${best.toFixed(2)} vs ${retrieval.similarity_threshold.toFixed(2)})`}, so
              the LLM wasn&apos;t called. Try rephrasing, selecting other documents, or lowering the threshold in Settings.
            </p>
          )}
        </div>

        {message.sources.length > 0 && (
          <div className="space-y-2">
            <p className="text-xs font-medium text-muted-foreground">Sources</p>
            <SourceList messageId={message.id} sources={message.sources} highlighted={highlighted} />
          </div>
        )}

        {retrieval && retrieval.candidates.length > 0 && <RetrievedContext retrieval={retrieval} />}

        <div className="flex items-center gap-3 text-xs text-muted-foreground">
          <Button variant="ghost" size="xs" onClick={() => void copy()} aria-label="Copy answer">
            {copied ? <Check /> : <Copy />} {copied ? "Copied" : "Copy"}
          </Button>
          {message.usage && (
            <span className="tabular-nums">
              {message.usage.model} · {message.usage.prompt_tokens}+{message.usage.completion_tokens} tokens ·{" "}
              {(message.usage.latency_ms / 1000).toFixed(1)} s
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

export function ThinkingMessage() {
  return (
    <div className="flex gap-3" aria-live="polite">
      <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-primary/10 text-primary">
        <Bot className="size-4" />
      </span>
      <div className="flex items-center gap-2 rounded-2xl rounded-tl-sm border bg-card px-4 py-3 text-sm text-muted-foreground">
        <span className="flex gap-1">
          {[0, 150, 300].map((delay) => (
            <span key={delay} className="size-1.5 animate-bounce rounded-full bg-current" style={{ animationDelay: `${delay}ms` }} />
          ))}
        </span>
        Searching your documents and writing an answer…
      </div>
    </div>
  );
}
