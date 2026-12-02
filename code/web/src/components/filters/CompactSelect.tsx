"use client";

import { ChevronDown } from "lucide-react";

type Props<T extends string | number> = {
  nhan: string;
  tuy_chon: readonly T[];
  gia_tri: T;
  onChange: (v: T) => void;
  hienThi?: (v: T) => string;
  parse?: (s: string) => T;
};

export function CompactSelect<T extends string | number>({ nhan, tuy_chon, gia_tri, onChange, hienThi, parse }: Props<T>) {
  return (
    <label className="flex min-w-0 flex-col gap-1 text-xs font-medium text-muted">
      {nhan}
      <span className="relative">
        <select
          value={String(gia_tri)}
          onChange={(e) => {
            const raw = e.target.value;
            const v = parse ? parse(raw) : (tuy_chon.find((t) => String(t) === raw) ?? tuy_chon[0]);
            onChange(v);
          }}
          className="h-9 w-full appearance-none rounded-lg border border-border bg-card px-3 pr-8 text-sm text-fg outline-none focus:border-accent"
        >
          {tuy_chon.map((v) => (
            <option key={String(v)} value={String(v)}>
              {hienThi ? hienThi(v) : String(v)}
            </option>
          ))}
        </select>
        <ChevronDown size={14} className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-muted" />
      </span>
    </label>
  );
}
