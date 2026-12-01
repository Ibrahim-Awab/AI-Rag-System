import { File, FileSpreadsheet, FileText, FileType2, Presentation } from "lucide-react";

import { cn } from "@/lib/utils";

const ICONS = {
  pdf: { icon: FileType2, className: "bg-red-500/10 text-red-600 dark:text-red-400" },
  docx: { icon: FileText, className: "bg-blue-500/10 text-blue-600 dark:text-blue-400" },
  pptx: { icon: Presentation, className: "bg-orange-500/10 text-orange-600 dark:text-orange-400" },
  xlsx: { icon: FileSpreadsheet, className: "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400" },
  txt: { icon: File, className: "bg-muted text-muted-foreground" },
} as const;

export function FileIcon({ type, className }: { type: string; className?: string }) {
  const { icon: Icon, className: tone } = ICONS[type as keyof typeof ICONS] ?? ICONS.txt;
  return (
    <span className={cn("flex size-9 shrink-0 items-center justify-center rounded-lg", tone, className)}>
      <Icon className="size-4" />
    </span>
  );
}
