"use client";

import { AlertTriangle, History, Loader2, MessageSquarePlus, Sparkles, Trash2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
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
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/hooks/use-api";
import { useHealth } from "@/hooks/use-health";
import { api, ApiError, errorMessage } from "@/lib/api";
import type { ConversationDetail } from "@/types/api";
import { ChatInput } from "./chat-input";
import { useChatContext } from "./chat-context";
import { ConversationList } from "./conversation-list";
import { DocumentFilter } from "./document-filter";
import { AssistantMessage, ThinkingMessage, UserMessage } from "./messages";
import { SuggestedQuestions } from "./suggested-questions";

/** Details the backend attaches to a failed answer, so the question can be shown and retried. */
function failedTurn(error: unknown): { conversation_id: string; message_id: string } | null {
  if (error instanceof ApiError && error.details && typeof error.details === "object" && "conversation_id" in error.details) {
    return error.details as { conversation_id: string; message_id: string };
  }
  return null;
}

export function ChatView({ conversationId }: { conversationId?: string }) {
  const router = useRouter();
  const { reloadConversations, rememberConversation, takeRememberedConversation } = useChatContext();

  const [detail, setDetail] = useState<ConversationDetail | null>(() =>
    conversationId ? (takeRememberedConversation(conversationId) ?? null) : null,
  );
  const [loadError, setLoadError] = useState<unknown>(null);
  const [input, setInput] = useState("");
  const [pendingQuestion, setPendingQuestion] = useState<string | null>(null);
  const [retryingId, setRetryingId] = useState<string | null>(null);
  const [selectedDocs, setSelectedDocs] = useState<string[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  const { data: documents } = useApi(() => api.listDocuments(), []);
  const { data: health } = useHealth();
  const llmMissing = health?.components.llm === "not_configured";
  const readyCount = documents?.filter((d) => d.status === "ready").length ?? 0;

  // Load (or refresh) an existing conversation.
  useEffect(() => {
    if (!conversationId) return;
    let cancelled = false;
    api
      .getConversation(conversationId)
      .then((loaded) => {
        if (cancelled) return;
        setDetail(loaded);
        // Continue with the document filter the conversation last used.
        const lastFilter = [...loaded.messages].reverse().find((m) => m.role === "user")?.document_filter;
        setSelectedDocs(lastFilter ?? []);
      })
      .catch((error) => !cancelled && setLoadError(error));
    return () => {
      cancelled = true;
    };
  }, [conversationId]);

  // Keep the newest message in view.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [detail?.messages.length, pendingQuestion]);

  /** After a new conversation is created, move to its URL without refetching (handed over via context). */
  function openNewConversation(created: ConversationDetail) {
    rememberConversation(created);
    void reloadConversations();
    router.replace(`/chat/${created.id}`, { scroll: false });
  }

  async function send(questionText?: string) {
    const question = (questionText ?? input).trim();
    if (!question || pendingQuestion) return;
    setInput("");
    setPendingQuestion(question);
    try {
      const response = await api.ask(question, detail?.id ?? null, selectedDocs);
      const next: ConversationDetail = {
        id: response.conversation_id,
        title: response.conversation_title,
        created_at: detail?.created_at ?? response.user_message.created_at,
        updated_at: response.message.created_at,
        messages: [...(detail?.messages ?? []), response.user_message, response.message],
      };
      if (detail) {
        setDetail(next);
        void reloadConversations();
      } else {
        openNewConversation(next);
      }
    } catch (error) {
      const failed = failedTurn(error);
      if (failed) {
        // The error is shown inline under the question, with a Retry button — no toast needed.
        // The question was saved with its error; show it with a Retry button.
        const reloaded = await api.getConversation(failed.conversation_id).catch(() => null);
        if (reloaded && !detail) openNewConversation(reloaded);
        else if (reloaded) setDetail(reloaded);
      } else {
        toast.error(errorMessage(error));
        setInput(question); // nothing was saved (e.g. no documents) — give the text back
      }
    } finally {
      setPendingQuestion(null);
    }
  }

  async function retry(messageId: string) {
    if (!detail) return;
    setRetryingId(messageId);
    try {
      const response = await api.retry(detail.id, messageId);
      setDetail({
        ...detail,
        messages: [...detail.messages.map((m) => (m.id === messageId ? response.user_message : m)), response.message],
      });
      void reloadConversations();
    } catch (error) {
      if (!failedTurn(error)) toast.error(errorMessage(error)); // otherwise it's shown inline again
      const reloaded = await api.getConversation(detail.id).catch(() => null);
      if (reloaded) setDetail(reloaded);
    } finally {
      setRetryingId(null);
    }
  }

  async function clearConversation() {
    if (!detail) return;
    try {
      await api.deleteConversation(detail.id);
      await reloadConversations();
      toast.success("Conversation cleared");
      router.push("/chat");
    } catch (error) {
      toast.error(errorMessage(error));
    }
  }

  const messages = detail?.messages ?? [];
  const lastMessage = messages[messages.length - 1];
  const loadingExisting = !!conversationId && !detail && loadError == null;
  const isEmpty = !conversationId && messages.length === 0 && !pendingQuestion;

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Header */}
      <div className="flex h-14 shrink-0 items-center gap-2 border-b px-4">
        <Sheet open={historyOpen} onOpenChange={setHistoryOpen}>
          <SheetTrigger asChild>
            <Button variant="ghost" size="icon-sm" className="lg:hidden" aria-label="Conversation history">
              <History />
            </Button>
          </SheetTrigger>
          <SheetContent side="left" className="w-72 p-0">
            <SheetTitle className="sr-only">Conversations</SheetTitle>
            <ConversationList onNavigate={() => setHistoryOpen(false)} />
          </SheetContent>
        </Sheet>
        <h1 className="min-w-0 flex-1 truncate text-sm font-medium">{detail?.title ?? "New conversation"}</h1>
        {documents && <DocumentFilter documents={documents} selected={selectedDocs} onChange={setSelectedDocs} />}
        {detail && (
          <AlertDialog>
            <AlertDialogTrigger asChild>
              <Button variant="ghost" size="icon-sm" aria-label="Clear conversation">
                <Trash2 />
              </Button>
            </AlertDialogTrigger>
            <AlertDialogContent>
              <AlertDialogHeader>
                <AlertDialogTitle>Clear this conversation?</AlertDialogTitle>
                <AlertDialogDescription>All {messages.length} messages will be deleted. This can&apos;t be undone.</AlertDialogDescription>
              </AlertDialogHeader>
              <AlertDialogFooter>
                <AlertDialogCancel>Cancel</AlertDialogCancel>
                <AlertDialogAction variant="destructive" onClick={() => void clearConversation()}>Clear</AlertDialogAction>
              </AlertDialogFooter>
            </AlertDialogContent>
          </AlertDialog>
        )}
        {detail && (
          <Button variant="ghost" size="icon-sm" asChild aria-label="New chat">
            <Link href="/chat"><MessageSquarePlus /></Link>
          </Button>
        )}
      </div>

      {/* Messages */}
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-3xl space-y-6 px-4 py-6">
          {loadingExisting && (
            <div className="space-y-6">
              <Skeleton className="ml-auto h-10 w-2/3 rounded-2xl" />
              <Skeleton className="h-32 w-5/6 rounded-2xl" />
            </div>
          )}
          {loadError != null && (
            <div className="flex flex-col items-center gap-3 py-16 text-center">
              <AlertTriangle className="size-6 text-destructive" />
              <p className="text-sm">{errorMessage(loadError)}</p>
              <Button asChild variant="outline" size="sm"><Link href="/chat">Start a new chat</Link></Button>
            </div>
          )}

          {isEmpty && (
            <div className="flex flex-col items-center gap-6 py-10 text-center">
              <span className="flex size-12 items-center justify-center rounded-2xl bg-primary/10 text-primary">
                <Sparkles className="size-6" />
              </span>
              <div className="space-y-1.5">
                <h2 className="text-xl font-semibold tracking-tight">Ask your documents anything</h2>
                <p className="max-w-md text-sm text-muted-foreground">
                  Answers are written only from passages found in your files, with numbered citations you can inspect.
                </p>
              </div>
              {documents && readyCount === 0 ? (
                <div className="rounded-xl border border-dashed p-6 text-sm text-muted-foreground">
                  No documents are ready yet.{" "}
                  <Link href="/documents" className="font-medium text-primary hover:underline">Upload some first</Link>.
                </div>
              ) : (
                <SuggestedQuestions documentIds={selectedDocs} onPick={(q) => void send(q)} />
              )}
            </div>
          )}

          {messages.map((message) =>
            message.role === "user" ? (
              <UserMessage
                key={message.id}
                message={message}
                canRetry={message.id === lastMessage?.id && !!message.error}
                retrying={retryingId === message.id}
                onRetry={() => void retry(message.id)}
              />
            ) : (
              <AssistantMessage key={message.id} message={message} />
            ),
          )}

          {pendingQuestion && (
            <>
              <UserMessage message={{ content: pendingQuestion, error: null }} />
              <ThinkingMessage />
            </>
          )}
          <div ref={bottomRef} />
        </div>
      </div>

      {/* Composer */}
      <div className="shrink-0 border-t bg-background/80 px-4 py-3 backdrop-blur">
        <div className="mx-auto w-full max-w-3xl space-y-2">
          {llmMissing && (
            <p className="flex items-center gap-1.5 text-xs text-warning">
              <AlertTriangle className="size-3.5" /> No LLM key configured — only &ldquo;not found&rdquo; answers can be given.
            </p>
          )}
          <ChatInput
            value={input}
            onChange={setInput}
            onSubmit={() => void send()}
            sending={!!pendingQuestion}
            disabled={loadingExisting || retryingId != null}
          />
          <p className="text-center text-[11px] text-muted-foreground">
            Enter to send · Shift+Enter for a new line ·{" "}
            {selectedDocs.length ? `searching ${selectedDocs.length} selected document${selectedDocs.length > 1 ? "s" : ""}` : "searching all documents"}
            {pendingQuestion && <Loader2 className="ml-1 inline size-3 animate-spin" />}
          </p>
        </div>
      </div>
    </div>
  );
}
