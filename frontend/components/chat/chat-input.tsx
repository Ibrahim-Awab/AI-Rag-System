"use client";

import { ArrowUp, Loader2 } from "lucide-react";
import { useEffect, useRef, type KeyboardEvent } from "react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";

const MAX_LENGTH = 2000; // backend limit

export function ChatInput({
  value,
  onChange,
  onSubmit,
  sending,
  disabled,
  placeholder,
}: {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  sending: boolean;
  disabled?: boolean;
  placeholder?: string;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const canSend = value.trim().length > 0 && !sending && !disabled;

  // Re-focus after an answer arrives.
  useEffect(() => {
    if (!sending) ref.current?.focus();
  }, [sending]);

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    // Enter sends, Shift+Enter adds a new line (and never send mid-IME composition).
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      if (canSend) onSubmit();
    }
  }

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (canSend) onSubmit();
      }}
      className="relative rounded-2xl border bg-card shadow-sm focus-within:ring-2 focus-within:ring-ring/50"
    >
      <Textarea
        ref={ref}
        value={value}
        onChange={(e) => onChange(e.target.value.slice(0, MAX_LENGTH))}
        onKeyDown={onKeyDown}
        placeholder={placeholder ?? "Ask a question about your documents…"}
        rows={1}
        disabled={disabled}
        className="max-h-48 min-h-12 resize-none border-0 bg-transparent py-3.5 pr-14 shadow-none focus-visible:ring-0 dark:bg-transparent"
        aria-label="Your question"
      />
      <Button type="submit" size="icon-sm" disabled={!canSend} className="absolute right-2.5 bottom-2.5 rounded-full" aria-label="Send">
        {sending ? <Loader2 className="animate-spin" /> : <ArrowUp />}
      </Button>
      {value.length > MAX_LENGTH * 0.9 && (
        <span className="absolute right-14 bottom-3.5 text-xs text-muted-foreground tabular-nums">{value.length}/{MAX_LENGTH}</span>
      )}
    </form>
  );
}
