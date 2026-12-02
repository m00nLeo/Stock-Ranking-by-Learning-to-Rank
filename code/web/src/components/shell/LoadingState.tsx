// Màn hình đang tải — dùng khi trang đã xoá bộ lọc/dữ liệu cũ và đang chờ lượt fetch đầu tiên trả
// về (trước đó các trang chỉ để trống, không có phản hồi gì cho người dùng trong lúc chờ). Phong
// cách tham khảo một thiết kế loading hiện đại (vòng tròn xoay kiểu "indeterminate" co giãn độ dài
// nét vẽ + icon thương hiệu chuyển động ở giữa) — thay icon minh hoạ gốc bằng chính logo Rankfolio
// (ba thanh cột), animation đổi thành "cột cao lên/thấp xuống" cho đúng tinh thần một sản phẩm xem
// dữ liệu cổ phiếu, thay vì chỉ trôi nổi (drift) như bản gốc.
type Props = {
  tieuDe: string;
  moTa?: string;
  // true: dùng ở khung nhỏ có chiều cao cố định (vd ô biểu đồ h-80) — thu nhỏ vòng tròn/khoảng đệm
  // để không tràn khung, thay vì giữ nguyên kích thước toàn trang.
  gonGang?: boolean;
};

export function LoadingState({ tieuDe, moTa, gonGang = false }: Props) {
  const congRong = gonGang ? 80 : 128; // px, tương ứng h-20 / h-32
  const congBadge = gonGang ? 36 : 56; // px, tương ứng h-9 / h-14
  const congIcon = gonGang ? 18 : 28;

  return (
    <div
      className={"rfl-loading flex h-full flex-col items-center justify-center gap-5 " + (gonGang ? "py-4" : "py-20")}
    >
      <div className="relative flex items-center justify-center" style={{ width: congRong, height: congRong }}>
        <svg
          viewBox="0 0 100 100"
          className="absolute inset-0 h-full w-full"
          style={{ animation: "rfl-spin 2.6s linear infinite" }}
          aria-hidden
        >
          <circle cx="50" cy="50" r="46" fill="none" stroke="var(--accent-soft)" strokeWidth="4" />
          <circle
            cx="50"
            cy="50"
            r="46"
            fill="none"
            stroke="var(--accent)"
            strokeWidth="4.2"
            strokeLinecap="round"
            pathLength={300}
            strokeDasharray="300"
            style={{ animation: "rfl-sweep 2.6s cubic-bezier(0.16, 1, 0.3, 1) infinite" }}
          />
        </svg>
        <div
          className="flex items-center justify-center rounded-2xl bg-accent"
          style={{ width: congBadge, height: congBadge }}
        >
          <svg width={congIcon} height={congIcon} viewBox="0 0 28 28" fill="none" aria-hidden>
            <rect
              x="6"
              y="15"
              width="4"
              height="7"
              rx="1.2"
              className="fill-accent-fg"
              opacity="0.55"
              style={{ transformOrigin: "7px 22px", animation: "rfl-bar-grow 1.4s ease-in-out infinite" }}
            />
            <rect
              x="12"
              y="10"
              width="4"
              height="12"
              rx="1.2"
              className="fill-accent-fg"
              opacity="0.8"
              style={{ transformOrigin: "14px 22px", animation: "rfl-bar-grow 1.4s ease-in-out infinite 0.15s" }}
            />
            <rect
              x="18"
              y="5"
              width="4"
              height="17"
              rx="1.2"
              className="fill-accent-fg"
              style={{ transformOrigin: "20px 22px", animation: "rfl-bar-grow 1.4s ease-in-out infinite 0.3s" }}
            />
          </svg>
        </div>
      </div>
      <div role="status" aria-live="polite" className="flex max-w-xs flex-col items-center gap-1 text-center">
        <p className="text-sm font-semibold text-fg">{tieuDe}</p>
        {moTa && !gonGang && <p className="text-xs text-muted">{moTa}</p>}
      </div>
    </div>
  );
}
