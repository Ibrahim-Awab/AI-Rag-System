import { FileQuestion } from "lucide-react";
import Link from "next/link";

import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-4 p-8 text-center">
      <FileQuestion className="size-8 text-muted-foreground" />
      <div className="space-y-1">
        <h1 className="text-xl font-semibold">Page not found</h1>
        <p className="text-sm text-muted-foreground">This page doesn&apos;t exist.</p>
      </div>
      <Button asChild variant="outline"><Link href="/">Back to dashboard</Link></Button>
    </div>
  );
}
