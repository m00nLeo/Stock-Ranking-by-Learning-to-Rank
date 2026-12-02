"use client";

// Nút mở lịch dạng popover (bấm mới hiện, đóng khi chọn ngày/bấm ra ngoài/nhấn Escape) — bọc
// `DateCalendar` hiện có, KHÔNG sửa logic bên trong (tập ngày hợp lệ, cách khoá ngày).
import * as Popover from "@radix-ui/react-popover";
import { CalendarDays } from "lucide-react";
import { useState } from "react";

import { DateCalendar } from "./DateCalendar";

type Props = {
  ngayHopLe: string[];
  gia_tri: string | null;
  onChange: (iso: string) => void;
  nhan?: string;
  trongRong?: string;
};

export function PopoverCalendarTrigger({ ngayHopLe, gia_tri, onChange, nhan = "Ngày", trongRong = "Chọn ngày" }: Props) {
  const [open, setOpen] = useState(false);

  return (
    <label className="flex min-w-0 flex-col gap-1 text-xs font-medium text-muted">
      {nhan}
      <Popover.Root open={open} onOpenChange={setOpen}>
        <Popover.Trigger asChild>
          <button
            type="button"
            className="flex h-9 w-full items-center gap-2 truncate rounded-lg border border-border bg-card px-3 text-sm text-fg hover:border-accent"
          >
            <CalendarDays size={14} className="shrink-0 text-muted" />
            <span className="truncate">{gia_tri ?? trongRong}</span>
          </button>
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content align="start" sideOffset={8} className="z-50">
            <DateCalendar
              ngayHopLe={ngayHopLe}
              gia_tri={gia_tri}
              onChange={(iso) => {
                onChange(iso);
                setOpen(false);
              }}
            />
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
    </label>
  );
}
