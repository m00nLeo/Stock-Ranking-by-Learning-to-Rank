"use client";

// Biểu đồ nến (candlestick) + khối lượng, phong cách tối giản kiểu TradingView — tỉ lệ hoàn toàn
// theo đúng dữ liệu OHLCV thật của mã đang xem (không phải ảnh minh hoạ tĩnh). Recharts không có
// sẵn loại biểu đồ nến — dựng bằng một `Bar` có `dataKey` trả về khoảng [low, high] (Recharts hỗ
// trợ bar dạng khoảng giá trị), rồi tự vẽ lại toàn bộ thân nến bằng `shape` tuỳ biến: khung
// [x, y, width, height] Recharts tính sẵn cho khoảng low–high chính là hệ toạ độ dùng để nội suy
// vị trí open/close bên trong, không cần tự tính thang đo riêng.
//
// Phóng to/thu nhỏ bằng cuộn chuột: Recharts không hỗ trợ sẵn — tự quản lý một "khoảng hiển thị"
// [start, end] (chỉ số trong mảng dữ liệu đầy đủ), cuộn chuột thu hẹp/mở rộng khoảng này quanh vị
// trí con trỏ, rồi CHỈ truyền đúng đoạn dữ liệu đã cắt cho ComposedChart — không phải zoom CSS
// (transform/scale), nên trục và tooltip vẫn đúng giá trị thật ở mọi mức phóng to.
import { useEffect, useMemo, useRef, useState } from "react";
import { Bar, CartesianGrid, Cell, ComposedChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { useNgonNgu } from "@/components/shell/LanguageContext";
import type { GiaDiem } from "@/lib/types";

type DiemNen = GiaDiem & { open: number; high: number; low: number; volume: number };

function laDayDuOhlcv(diem: GiaDiem[]): diem is DiemNen[] {
  const d0 = diem[0];
  return !!d0 && d0.open !== undefined && d0.high !== undefined && d0.low !== undefined && d0.volume !== undefined;
}

type ThanNenProps = { x?: number; y?: number; width?: number; height?: number; payload?: DiemNen };

function ThanNen({ x = 0, y = 0, width = 0, height = 0, payload }: ThanNenProps) {
  if (!payload) return null;
  const { open, close, high, low } = payload;
  if (high === low) return null;
  const tang = close >= open;
  const mau = tang ? "var(--up)" : "var(--down)";
  const tyLe = height / (high - low);
  const yMo = y + (high - open) * tyLe;
  const yDong = y + (high - close) * tyLe;
  const yThan = Math.min(yMo, yDong);
  const caoThan = Math.max(1, Math.abs(yDong - yMo));
  const giuaX = x + width / 2;
  // Thân nến gần lấp đầy chiều rộng Recharts cấp cho mỗi nến (đã tự tính theo đúng `barSize` truyền
  // vào) — giống phong cách TradingView (nến gần như chạm nhau), thay vì chỉ chiếm 60% để trống hai
  // bên như trước.
  const rongThan = Math.max(2, width * 0.85);
  return (
    <g>
      <line x1={giuaX} x2={giuaX} y1={y} y2={y + height} stroke={mau} strokeWidth={1} />
      <rect x={giuaX - rongThan / 2} y={yThan} width={rongThan} height={caoThan} fill={mau} />
    </g>
  );
}

type ChuThichProps = { active?: boolean; payload?: { payload: DiemNen }[]; label?: string };

function ChuThichNoiDung({ active, payload, label }: ChuThichProps) {
  const { ngonNgu, t } = useNgonNgu();
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="rounded-lg border border-border bg-card-elevated px-3 py-2 text-xs shadow-md">
      <p className="mb-1 font-medium text-fg">{label}</p>
      <p className="tabular-nums text-muted">
        {t.candlestick.open} {d.open.toFixed(3)} · {t.candlestick.high} {d.high.toFixed(3)} · {t.candlestick.low} {d.low.toFixed(3)} ·{" "}
        {t.candlestick.close} {d.close.toFixed(3)}
      </p>
      <p className="tabular-nums text-muted">
        {t.candlestick.volume} {Math.round(d.volume).toLocaleString(ngonNgu === "vi" ? "vi-VN" : "en-US")}
      </p>
    </div>
  );
}

// Nhãn giá hiện tại trên trục phải — kiểu "ô giá" TradingView: một hộp màu (xanh/đỏ theo nến cuối
// tăng/giảm) đè lên đúng vị trí trục giá tương ứng với giá đóng cửa gần nhất, nối với nến cuối cùng
// bằng một đường kẻ ngang đứt nét (`ReferenceLine` tự vẽ). `viewBox` Recharts truyền vào cho label
// của `ReferenceLine` ngang chính là {x, y, width, height: 0} của đường kẻ đó — `x + width` là rìa
// phải của vùng vẽ (trước khi vào phần trục Y), nên hộp giá vẽ bắt đầu từ đúng điểm này.
type NhanGiaProps = { viewBox?: { x: number; y: number; width: number; height: number }; mau: string; gia: number };

function NhanGiaHienTai({ viewBox, mau, gia }: NhanGiaProps) {
  if (!viewBox) return null;
  const { x, y, width } = viewBox;
  const rongHop = 56;
  const caoHop = 16;
  const xHop = x + width;
  return (
    <g>
      <rect x={xHop} y={y - caoHop / 2} width={rongHop} height={caoHop} fill={mau} />
      <text x={xHop + rongHop / 2} y={y} dy={4} textAnchor="middle" fontSize={11} fontWeight={600} fill="#fff">
        {gia.toFixed(3)}
      </text>
    </g>
  );
}

const SO_NEN_TOI_THIEU = 10; // không cho phóng to quá mức này, chart mất hết ngữ cảnh xung quanh
const HE_SO_MOI_LAN_CUON = 0.85;

export function CandlestickChart({ data }: { data: GiaDiem[] }) {
  const { t } = useNgonNgu();
  const coOhlcv = laDayDuOhlcv(data);
  const khungRef = useRef<HTMLDivElement>(null);
  const [khoang, setKhoang] = useState<[number, number]>([0, Math.max(0, data.length - 1)]);
  const [rongKhung, setRongKhung] = useState(0);

  // Recharts tự chia đều bề rộng biểu đồ cho MỌI `Bar` không khai báo `barSize` theo cùng một nhóm
  // category (kể cả Bar khối lượng và Bar thân nến dù khác trục y) — khi phóng to (ít nến hơn) mà
  // không tự khai `barSize`, Recharts vẫn áp cùng tỉ lệ chia mặc định nên nến gần như không to ra,
  // chỉ có khoảng cách giữa các nến rộng thêm (đúng hiện tượng người dùng phản ánh). Vì vậy tự đo bề
  // rộng khung (ResizeObserver) rồi tự tính `barSize` theo đúng số nến đang hiển thị — số nến càng ít
  // (zoom càng sâu) thì mỗi nến càng được cấp nhiều pixel hơn, đúng cảm giác phóng to kiểu TradingView.
  useEffect(() => {
    const el = khungRef.current;
    if (!el) return;
    const quanSat = new ResizeObserver(([entry]) => setRongKhung(entry.contentRect.width));
    quanSat.observe(el);
    return () => quanSat.disconnect();
  }, []);

  // Đổi mã/khung thời gian (mảng data đổi hẳn) thì về lại xem toàn bộ, không giữ mức phóng cũ của
  // mã trước — tránh tình trạng mở mã mới mà chart chỉ hiện một đoạn ngắn khó hiểu. Dùng kỹ thuật
  // "điều chỉnh state lúc render" (so với lượt render trước) thay vì useEffect.
  const [dataTruoc, setDataTruoc] = useState(data);
  if (data !== dataTruoc) {
    setDataTruoc(data);
    setKhoang([0, Math.max(0, data.length - 1)]);
  }

  useEffect(() => {
    const el = khungRef.current;
    if (!el || data.length < 2) return;

    // Cuộn chuột có thể bắn rất nhiều sự kiện `wheel` mỗi giây (nhanh hơn tốc độ khung hình) — nếu gọi
    // setKhoang() ngay trong từng sự kiện thì mỗi sự kiện kéo theo một lần Recharts vẽ lại toàn bộ SVG,
    // gây giật/lag. Thay vào đó: dồn (nhân dồn) hệ số phóng của mọi sự kiện đến trong cùng một khung
    // hình, chỉ commit MỘT lần setKhoang mỗi khung hình (requestAnimationFrame) — tần suất vẽ lại tối
    // đa bằng đúng tần suất khung hình của trình duyệt, mượt bất kể chuột bắn sự kiện nhanh cỡ nào.
    let heSoDon = 1;
    let xMoiNhat: number | null = null;
    let dangChoFrame = false;

    function apDungKhungHinh() {
      dangChoFrame = false;
      const heSo = heSoDon;
      const clientX = xMoiNhat;
      heSoDon = 1;
      xMoiNhat = null;
      if (clientX === null) return;
      setKhoang(([start, end]) => {
        const rong = end - start;
        if (rong <= 0) return [start, end];
        const rect = el!.getBoundingClientRect();
        const tiLeX = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
        const tamDiem = start + tiLeX * rong;
        const doDaiToiThieu = Math.min(SO_NEN_TOI_THIEU, data.length - 1);
        const rongMoi = Math.max(doDaiToiThieu, Math.min(data.length - 1, rong * heSo));
        let startMoi = tamDiem - (tamDiem - start) * (rongMoi / rong);
        let endMoi = startMoi + rongMoi;
        if (startMoi < 0) {
          endMoi -= startMoi;
          startMoi = 0;
        }
        if (endMoi > data.length - 1) {
          startMoi -= endMoi - (data.length - 1);
          endMoi = data.length - 1;
        }
        return [Math.max(0, Math.round(startMoi)), Math.min(data.length - 1, Math.round(endMoi))];
      });
    }

    function xuLyCuon(e: WheelEvent) {
      e.preventDefault();
      heSoDon *= e.deltaY < 0 ? HE_SO_MOI_LAN_CUON : 1 / HE_SO_MOI_LAN_CUON;
      xMoiNhat = e.clientX;
      if (!dangChoFrame) {
        dangChoFrame = true;
        requestAnimationFrame(apDungKhungHinh);
      }
    }

    el.addEventListener("wheel", xuLyCuon, { passive: false });
    return () => el.removeEventListener("wheel", xuLyCuon);
  }, [data]);

  const dataHienThi = useMemo(() => data.slice(khoang[0], khoang[1] + 1), [data, khoang]);
  const dangThuPhong = khoang[0] > 0 || khoang[1] < data.length - 1;
  const khoiLuongToiDa = useMemo(
    () => (coOhlcv ? Math.max(1, ...dataHienThi.map((d) => (d as DiemNen).volume)) : 0),
    [dataHienThi, coOhlcv]
  );

  // `barSize` tường minh cho nến/khối lượng, tính theo đúng bề rộng khung và số nến ĐANG hiển thị —
  // càng ít nến (zoom sâu) thì mỗi nến càng rộng, bỏ qua cách Recharts tự chia mặc định (vốn gây hiện
  // tượng nến không to ra khi zoom, chỉ cách xa nhau hơn).
  const rongMoiNen =
    rongKhung > 0 && dataHienThi.length > 0 ? Math.max(2, Math.min(60, (rongKhung / dataHienThi.length) * 0.72)) : undefined;
  const rongKhoiLuong = rongMoiNen ? Math.max(2, rongMoiNen * 0.72) : 6;

  // Nến cuối cùng ĐANG HIỂN THỊ (sau khi đã cắt theo mức zoom) — dùng để vẽ ô giá hiện tại trên trục.
  const nenCuoi = coOhlcv ? (dataHienThi[dataHienThi.length - 1] as DiemNen | undefined) : undefined;
  const mauNenCuoi = nenCuoi && nenCuoi.close >= nenCuoi.open ? "var(--up)" : "var(--down)";

  if (!coOhlcv) {
    // Dữ liệu cũ/mẫu chưa có OHLCV đầy đủ — vẫn hiển thị được đường giá đóng cửa, không vỡ giao diện.
    return (
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="t" tick={{ fontSize: 11 }} minTickGap={40} stroke="var(--muted)" />
          <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} stroke="var(--muted)" />
          <Tooltip contentStyle={{ background: "var(--card-elevated)", border: "1px solid var(--border)", fontSize: 12 }} />
          <Bar dataKey="close" fill="var(--accent)" />
        </ComposedChart>
      </ResponsiveContainer>
    );
  }

  return (
    <div ref={khungRef} className="relative h-full w-full">
      {dangThuPhong && (
        <button
          type="button"
          onClick={() => setKhoang([0, data.length - 1])}
          className="absolute right-1 top-0 z-10 rounded-md border border-border bg-card-elevated px-2 py-1 text-xs text-muted hover:text-fg"
        >
          {t.candlestick.showAll}
        </button>
      )}
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={dataHienThi} margin={{ top: 4, right: 58, left: 4, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="t" tick={{ fontSize: 11 }} minTickGap={50} stroke="var(--muted)" />
          {/* Trục giá đặt bên phải (orientation="right") — đúng quy ước các nền tảng biểu đồ tài
              chính (TradingView...), đồng thời là nơi ô giá hiện tại (ReferenceLine bên dưới) đè lên. */}
          <YAxis
            yAxisId="gia"
            orientation="right"
            tick={{ fontSize: 11 }}
            tickFormatter={(v: number) => v.toFixed(3)}
            domain={["auto", "auto"]}
            stroke="var(--muted)"
            width={58}
          />
          {/* Trục khối lượng nén xuống 1/4 dưới biểu đồ (domain max nhân 4) — cùng phong cách các nền
              tảng biểu đồ tài chính (khối lượng chỉ là ngữ cảnh phụ, không chiếm nửa biểu đồ). */}
          <YAxis yAxisId="khoiLuong" domain={[0, khoiLuongToiDa * 4]} hide />
          <Tooltip content={<ChuThichNoiDung />} />
          <Bar yAxisId="khoiLuong" dataKey="volume" barSize={rongKhoiLuong} isAnimationActive={false}>
            {dataHienThi.map((d, i) => (
              <Cell key={i} fill={(d as DiemNen).close >= (d as DiemNen).open ? "var(--up)" : "var(--down)"} fillOpacity={0.35} />
            ))}
          </Bar>
          <Bar
            yAxisId="gia"
            dataKey={(d: DiemNen) => [d.low, d.high]}
            shape={ThanNen}
            barSize={rongMoiNen}
            isAnimationActive={false}
          />
          {nenCuoi && (
            <ReferenceLine
              yAxisId="gia"
              y={nenCuoi.close}
              stroke={mauNenCuoi}
              strokeDasharray="3 3"
              strokeWidth={1}
              label={<NhanGiaHienTai mau={mauNenCuoi} gia={nenCuoi.close} />}
            />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
