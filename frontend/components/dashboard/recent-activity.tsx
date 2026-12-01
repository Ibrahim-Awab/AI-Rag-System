import { CheckCircle2, Loader2, MessageSquareText, XCircle } from "lucide-react";
import Link from "next/link";

import { timeAgo } from "@/lib/format";
import { cn } from "@/lib/utils";
import type { ActivityItem } from "@/types/api";

const KIND = {
  document_ready: { icon: CheckCircle2, tone: "text-success", verb: "Indexed" },
  document_failed: { icon: XCircle, tone: "text-destructive", verb: "Failed" },
  document_processing: { icon: Loader2, tone: "text-warning", verb: "Processing" },
  conversation: { icon: MessageSquareText, tone: "text-primary", verb: "Conversation" },
} as const;

export function RecentActivity({ items }: { items: ActivityItem[] }) {
  if (items.length === 0) {
    return <p className="py-6 text-center text-sm text-muted-foreground">No activity yet. Upload a document to get started.</p>;
  }
  return (
    <ul className="divide-y">
      {items.map((item) => {
        const { icon: Icon, tone, verb } = KIND[item.kind];
        const href = item.conversation_id ? `/chat/${item.conversation_id}` : "/documents";
        return (
          <li key={`${item.kind}-${item.document_id ?? item.conversation_id}`}>
            <Link href={href} className="-mx-2 flex items-start gap-3 rounded-md px-2 py-3 transition-colors hover:bg-muted/50">
              <Icon className={cn("mt-0.5 size-4 shrink-0", tone, item.kind === "document_processing" && "animate-spin")} />
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm">
                  <span className="text-muted-foreground">{verb} · </span>
                  <span className="font-medium">{item.title}</span>
                </p>
                {item.detail && <p className="truncate text-xs text-muted-foreground">{item.detail}</p>}
              </div>
              <span className="shrink-0 text-xs text-muted-foreground">{timeAgo(item.timestamp)}</span>
            </Link>
          </li>
        );
      })}
    </ul>
  );
}
