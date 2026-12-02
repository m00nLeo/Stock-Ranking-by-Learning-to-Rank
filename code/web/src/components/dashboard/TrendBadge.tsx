import { ArrowDown, ArrowUp, Minus } from "lucide-react";

export function TrendBadge({ diem }: { diem: number }) {
  const Icon = diem > 0.005 ? ArrowUp : diem < -0.005 ? ArrowDown : Minus;
  const mau = diem > 0.005 ? "text-up" : diem < -0.005 ? "text-down" : "text-muted";
  return (
    <span className={"inline-flex items-center gap-1 tabular-nums " + mau}>
      <Icon size={14} />
      {diem.toFixed(2)}
    </span>
  );
}
