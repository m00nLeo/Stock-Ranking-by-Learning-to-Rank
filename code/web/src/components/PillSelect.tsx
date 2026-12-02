"use client";

// Nút chọn nhanh dạng pill (tham khảo widget "LeadBot" — quick reply buttons), dùng cho các bộ lọc
// rời rạc có ít lựa chọn (K, h, mức chi phí).
type Props<T extends string | number> = {
  nhan: string;
  tuy_chon: readonly T[];
  gia_tri: T;
  onChange: (v: T) => void;
  hienThi?: (v: T) => string;
};

export function PillSelect<T extends string | number>({ nhan, tuy_chon, gia_tri, onChange, hienThi }: Props<T>) {
  return (
    <div className="flex items-center gap-2">
      <span className="text-xs font-medium text-muted">{nhan}</span>
      <div className="flex flex-wrap gap-1.5">
        {tuy_chon.map((v) => {
          const dang_chon = v === gia_tri;
          return (
            <button
              key={String(v)}
              type="button"
              onClick={() => onChange(v)}
              className={
                "rounded-full border px-3 py-1 text-sm transition-colors " +
                (dang_chon
                  ? "border-accent bg-accent text-accent-fg"
                  : "border-border bg-card text-fg hover:border-accent")
              }
            >
              {hienThi ? hienThi(v) : String(v)}
            </button>
          );
        })}
      </div>
    </div>
  );
}
