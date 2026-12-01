import { CheckCircle2, Loader2, XCircle } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import type { DocumentStatus } from "@/types/api";

const STYLES: Record<DocumentStatus, { label: string; className: string; icon: typeof Loader2 }> = {
  processing: { label: "Processing", className: "border-warning/30 bg-warning/10 text-warning", icon: Loader2 },
  ready: { label: "Ready", className: "border-success/30 bg-success/10 text-success", icon: CheckCircle2 },
  failed: { label: "Failed", className: "border-destructive/30 bg-destructive/10 text-destructive", icon: XCircle },
};

export function StatusBadge({ status }: { status: DocumentStatus }) {
  const { label, className, icon: Icon } = STYLES[status];
  return (
    <Badge variant="outline" className={cn("gap-1", className)}>
      <Icon className={cn("size-3", status === "processing" && "animate-spin")} />
      {label}
    </Badge>
  );
}
