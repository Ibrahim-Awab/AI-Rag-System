"use client";

import { MessageSquarePlus, MessageSquareText, Trash2 } from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useState } from "react";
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
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { api, errorMessage } from "@/lib/api";
import { timeAgo } from "@/lib/format";
import { cn } from "@/lib/utils";
import type { ConversationSummary } from "@/types/api";
import { useChatContext } from "./chat-context";

export function ConversationList({ onNavigate }: { onNavigate?: () => void }) {
  const { conversations, loadingConversations, conversationsError, reloadConversations } = useChatContext();
  const pathname = usePathname();
  const router = useRouter();
  const [deleting, setDeleting] = useState<ConversationSummary | null>(null);

  async function confirmDelete() {
    if (!deleting) return;
    const target = deleting;
    setDeleting(null);
    try {
      await api.deleteConversation(target.id);
      await reloadConversations();
      toast.success("Conversation deleted");
      if (pathname === `/chat/${target.id}`) router.push("/chat");
    } catch (error) {
      toast.error(errorMessage(error));
    }
  }

  return (
    <div className="flex h-full flex-col">
      <div className="p-3">
        <Button asChild className="w-full justify-start" variant="outline">
          <Link href="/chat" onClick={onNavigate}>
            <MessageSquarePlus /> New chat
          </Link>
        </Button>
      </div>
      <div className="flex-1 overflow-y-auto px-3 pb-3">
        <p className="px-2 pb-2 text-xs font-medium text-muted-foreground">History</p>
        {loadingConversations && !conversations ? (
          <div className="space-y-2">{Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-11 w-full" />)}</div>
        ) : conversationsError != null && !conversations ? (
          <p className="px-2 text-xs text-destructive">{errorMessage(conversationsError)}</p>
        ) : conversations?.length === 0 ? (
          <p className="px-2 text-xs text-muted-foreground">No conversations yet.</p>
        ) : (
          <ul className="space-y-0.5">
            {conversations?.map((c) => {
              const active = pathname === `/chat/${c.id}`;
              return (
                <li key={c.id} className="group relative">
                  <Link
                    href={`/chat/${c.id}`}
                    onClick={onNavigate}
                    className={cn(
                      "flex items-start gap-2 rounded-md py-2 pr-9 pl-2 text-sm transition-colors",
                      active ? "bg-primary/10 text-primary" : "hover:bg-muted",
                    )}
                  >
                    <MessageSquareText className="mt-0.5 size-4 shrink-0 opacity-60" />
                    <span className="min-w-0">
                      <span className="block truncate">{c.title}</span>
                      <span className="block text-xs text-muted-foreground">{timeAgo(c.updated_at)}</span>
                    </span>
                  </Link>
                  <Button
                    variant="ghost"
                    size="icon-xs"
                    aria-label={`Delete "${c.title}"`}
                    onClick={() => setDeleting(c)}
                    className="absolute top-2 right-1.5 opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
                  >
                    <Trash2 />
                  </Button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <AlertDialog open={!!deleting} onOpenChange={(open) => !open && setDeleting(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete this conversation?</AlertDialogTitle>
            <AlertDialogDescription>&ldquo;{deleting?.title}&rdquo; and all its messages will be removed.</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction variant="destructive" onClick={() => void confirmDelete()}>Delete</AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
