"use client";

import { Lightbulb } from "lucide-react";

import { useApi } from "@/hooks/use-api";
import { api } from "@/lib/api";

/** Example questions generated when the documents were processed (see suggestion_service.py). */
export function SuggestedQuestions({ documentIds, onPick }: { documentIds: string[]; onPick: (question: string) => void }) {
  const { data } = useApi(() => api.suggestions(documentIds), [documentIds.join(",")]);
  if (!data?.suggestions.length) return null;
  return (
    <div className="grid w-full gap-2 sm:grid-cols-2">
      {data.suggestions.map((question) => (
        <button
          key={question}
          type="button"
          onClick={() => onPick(question)}
          className="flex items-start gap-2 rounded-xl border bg-card p-3 text-left text-sm transition-colors hover:border-primary/40 hover:bg-primary/5"
        >
          <Lightbulb className="mt-0.5 size-4 shrink-0 text-primary" />
          {question}
        </button>
      ))}
    </div>
  );
}
