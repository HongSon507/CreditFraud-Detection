"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { LayoutDashboard, ScanSearch } from "lucide-react";

import { useApiStatus, type ApiStatus } from "@/hooks/use-api-status";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { href: "/", label: "Dashboard", icon: LayoutDashboard },
  { href: "/predict", label: "Predict", icon: ScanSearch },
] as const;

const STATUS_VIEW: Record<ApiStatus, { label: string; dot: string }> = {
  checking: { label: "Checking API", dot: "bg-muted-foreground animate-pulse" },
  online: { label: "API online", dot: "bg-legit" },
  "no-model": { label: "Model not loaded", dot: "bg-yellow-400" },
  offline: { label: "API offline", dot: "bg-fraud" },
};

function isActive(pathname: string, href: string): boolean {
  return href === "/" ? pathname === "/" : pathname.startsWith(href);
}

function Logo() {
  return (
    <span className="text-lg font-semibold tracking-tight">
      Fraud<span className="text-primary">Watch</span>
    </span>
  );
}

function StatusIndicator() {
  const status = useApiStatus();
  const view = STATUS_VIEW[status];
  return (
    <div className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
      <span className={cn("size-2.5 rounded-full", view.dot)} aria-hidden />
      {view.label}
    </div>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();

  return (
    <div className="flex min-h-screen">
      <aside className="hidden w-56 shrink-0 flex-col border-r border-sidebar-border bg-sidebar p-4 md:flex">
        <Link href="/" className="mb-8 px-2 pt-1">
          <Logo />
        </Link>
        <nav className="flex flex-col gap-1" aria-label="Main">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              aria-current={isActive(pathname, href) ? "page" : undefined}
              className={cn(
                "flex items-center gap-2 rounded-lg px-3 py-2 text-sm text-sidebar-foreground/70 transition-colors hover:bg-sidebar-accent hover:text-sidebar-accent-foreground",
                isActive(pathname, href) && "bg-sidebar-accent text-sidebar-accent-foreground",
              )}
            >
              <Icon className="size-4" />
              {label}
            </Link>
          ))}
        </nav>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 items-center justify-between gap-4 border-b border-border px-4 md:px-6">
          <div className="flex items-center gap-4 md:hidden">
            <Link href="/">
              <Logo />
            </Link>
            <nav className="flex gap-1" aria-label="Main">
              {NAV_ITEMS.map(({ href, label }) => (
                <Link
                  key={href}
                  href={href}
                  aria-current={isActive(pathname, href) ? "page" : undefined}
                  className={cn(
                    "rounded-md px-2 py-1 text-sm text-muted-foreground hover:text-foreground",
                    isActive(pathname, href) && "bg-accent text-foreground",
                  )}
                >
                  {label}
                </Link>
              ))}
            </nav>
          </div>
          <span className="hidden text-sm text-muted-foreground md:block">
            Credit card fraud detection
          </span>
          <StatusIndicator />
        </header>
        <main className="flex-1 p-4 md:p-6">{children}</main>
      </div>
    </div>
  );
}
