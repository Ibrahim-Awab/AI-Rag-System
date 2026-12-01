"use client";

import { Menu } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetHeader, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { NavLinks } from "./app-sidebar";
import { BackendStatus } from "./backend-status";
import { Brand } from "./brand";
import { ThemeToggle } from "./theme-toggle";

export function MobileHeader() {
  const [open, setOpen] = useState(false);
  return (
    <header className="flex h-14 shrink-0 items-center justify-between border-b px-4 md:hidden">
      <Sheet open={open} onOpenChange={setOpen}>
        <SheetTrigger asChild>
          <Button variant="ghost" size="icon-sm" aria-label="Open menu">
            <Menu />
          </Button>
        </SheetTrigger>
        <SheetContent side="left" className="w-64 p-0">
          <SheetHeader className="border-b">
            <SheetTitle asChild>
              <div><Brand /></div>
            </SheetTitle>
          </SheetHeader>
          <div className="flex flex-1 flex-col justify-between p-3">
            <NavLinks onNavigate={() => setOpen(false)} />
            <BackendStatus />
          </div>
        </SheetContent>
      </Sheet>
      <Brand />
      <ThemeToggle />
    </header>
  );
}
