import { BookOpenText } from "lucide-react";
import Link from "next/link";

export function Brand() {
  return (
    <Link href="/" className="flex items-center gap-2.5 font-semibold tracking-tight">
      <span className="flex size-8 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-sm">
        <BookOpenText className="size-4" />
      </span>
      <span>DocQA</span>
    </Link>
  );
}
