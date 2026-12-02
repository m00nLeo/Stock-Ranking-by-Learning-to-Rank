import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";

type Props = {
  icon: LucideIcon;
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  tone?: "accent" | "up" | "down" | "amber";
};

const TONE_BG: Record<NonNullable<Props["tone"]>, string> = {
  accent: "bg-accent-soft text-accent",
  up: "bg-up-bg text-up",
  down: "bg-down-bg text-down",
  amber: "bg-amber-bg text-amber",
};

export function StatCard({ icon: Icon, label, value, sub, tone = "accent" }: Props) {
  return (
    <div className="flex flex-1 min-w-[180px] items-start gap-3 rounded-xl border border-border bg-card p-4">
      <span className={"flex h-10 w-10 shrink-0 items-center justify-center rounded-lg " + TONE_BG[tone]}>
        <Icon size={20} />
      </span>
      <div className="min-w-0">
        <p className="text-xs font-medium text-muted">{label}</p>
        <p className="truncate text-lg font-semibold tabular-nums text-fg">{value}</p>
        {sub && <p className="text-xs text-muted">{sub}</p>}
      </div>
    </div>
  );
}
