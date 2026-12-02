"use client";

// Trang "Xu hướng": gộp xu_huong (xác suất tăng/ngang/giảm tại một ngày as-of) và biểu đồ giá đóng
// cửa của MỘT mã — cả hai đều xoay quanh "một mã cổ phiếu", nên dùng chung ô chọn mã (quyết định
// thiết kế riêng của phiên thực thi: không tách thành hai ô chọn độc lập). Mặc định mã = hạng 1 tại
// ngày cuối tập test, khung h=5.
import { useEffect, useState } from "react";

import { PopoverCalendarTrigger } from "@/components/calendar/PopoverCalendarTrigger";
import { CandlestickChart } from "@/components/chart/CandlestickChart";
import { TrendBadge } from "@/components/dashboard/TrendBadge";
import { TickerLogo } from "@/components/TickerLogo";
import { CompactSelect } from "@/components/filters/CompactSelect";
import { CompanyCombobox } from "@/components/filters/CompanyCombobox";
import { NGANH_TUY_CHON, SAN_TUY_CHON } from "@/components/filters/FilterBar";
import { useNgonNgu } from "@/components/shell/LanguageContext";
import { LoadingState } from "@/components/shell/LoadingState";
import {
  layDanhSachMaCongTyTaiNgay,
  layGia,
  layNgayHopLe,
  layXepHang,
  layXuHuong,
} from "@/lib/api";
import { NHAN_NGANH } from "@/lib/i18n/translations";
import { H_HOP_LE, isLoi, type Gia, type XuHuong } from "@/lib/types";

function HangXacSuat({
  nhan,
  gia_tri,
  mau,
}: {
  nhan: string;
  gia_tri: number;
  mau: "up" | "down" | "muted";
}) {
  const phanTram = Math.round(gia_tri * 100);
  const mauThanh =
    mau === "up" ? "bg-up" : mau === "down" ? "bg-down" : "bg-muted";
  const mauChu =
    mau === "up" ? "text-up" : mau === "down" ? "text-down" : "text-fg";
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between text-sm">
        <span className="text-muted">{nhan}</span>
        <span className={"font-medium tabular-nums " + mauChu}>
          {phanTram}%
        </span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-card-elevated">
        <div
          className={"h-full rounded-full " + mauThanh}
          style={{ width: `${phanTram}%` }}
        />
      </div>
    </div>
  );
}

export function TrendChart() {
  const { ngonNgu, t } = useNgonNgu();
  const nhanNganh = (v: (typeof NGANH_TUY_CHON)[number]) => (v === "Tất cả" ? t.common.all : NHAN_NGANH[ngonNgu][v] ?? v);
  const nhanKhungThoiGian: Record<(typeof H_HOP_LE)[number], string> = {
    5: t.filterBar.days(5),
    10: t.filterBar.days(10),
    21: t.filterBar.days(21),
  };
  const [h, setH] = useState<(typeof H_HOP_LE)[number]>(5);
  const [ngayHopLe, setNgayHopLe] = useState<string[]>([]);
  const [ngay, setNgay] = useState<string | null>(null);
  const [san, setSan] = useState<(typeof SAN_TUY_CHON)[number]>("Tất cả");
  const [nganh, setNganh] = useState<(typeof NGANH_TUY_CHON)[number]>("Tất cả");
  const [ma, setMa] = useState<string>("");
  const [macHopLeTaiNgay, setMacHopLeTaiNgay] = useState<Set<string> | null>(
    null,
  );
  const [gia, setGia] = useState<Gia | null>(null);
  const [xuHuong, setXuHuong] = useState<XuHuong | null>(null);
  const [loi, setLoi] = useState<string | null>(null);
  const [loiXuHuong, setLoiXuHuong] = useState<string | null>(null);

  // Lưới ngày hợp lệ cho h đang chọn.
  useEffect(() => {
    layNgayHopLe(h).then((r) => {
      if (isLoi(r)) return;
      setNgayHopLe(r.ngay);
      setNgay((hien_tai) =>
        hien_tai && r.ngay.includes(hien_tai)
          ? hien_tai
          : (r.ngay[r.ngay.length - 1] ?? null),
      );
    });
  }, [h]);

  // Mặc định mã = hạng 1 tại ngày cuối tập test (khung 5 phiên) — chỉ chạy một lần lúc mở trang.
  useEffect(() => {
    layNgayHopLe(5).then((r) => {
      if (isLoi(r) || r.ngay.length === 0) return;
      layXepHang(r.ngay[r.ngay.length - 1], 5, 5).then((r2) => {
        if (!isLoi(r2) && r2.danh_sach[0]) {
          setMa((hien_tai) => hien_tai || r2.danh_sach[0].ma);
        }
      });
    });
  }, []);

  // Lưu ý (react-hooks/set-state-in-effect): KHÔNG gọi setState đồng bộ ngay đầu thân effect (trước
  // mọi `await`/callback bất đồng bộ) — luật này coi đó là tác dụng phụ ngay trong lần render effect
  // chạy, dễ gây render dây chuyền. Hai effect dưới đây chỉ early-return khi thiếu tham số, không tự
  // xoá state — việc xoá `gia`/`loi`/`xuHuong` khi `ma` bị bỏ chọn dồn về đúng những nơi THỰC SỰ đặt
  // `ma` về rỗng (handler đổi sàn, và callback bất đồng bộ của effect lọc theo ngày bên dưới).
  useEffect(() => {
    if (!ma) return;
    layGia(ma).then((r) => {
      if (isLoi(r)) {
        setLoi(r.loi);
        setGia(null);
      } else {
        setLoi(null);
        setGia(r);
      }
    });
  }, [ma]);

  useEffect(() => {
    if (!ma || !ngay) return;
    layXuHuong(ma, ngay, h).then((r) => {
      if (isLoi(r)) {
        setLoiXuHuong(r.loi);
      } else {
        setLoiXuHuong(null);
        setXuHuong(r);
      }
    });
  }, [ma, ngay, h]);

  // Không phải mã nào trong vũ trụ cố định cũng có dữ liệu giá/dự báo hợp lệ ở MỌI ngày trong giai
  // đoạn test — đồng bộ ô chọn mã với đúng ngày quyết định đang xem (vũ trụ U_t), tránh chọn phải một
  // mã rồi gặp lỗi "không có dữ liệu giá" (vd. mã BXH). Đổi ngày/khung thời gian thì bỏ chọn mã cũ nếu
  // mã đó không còn hợp lệ ở ngày mới (setState xoá state chỉ xảy ra bên trong callback bất đồng bộ
  // của `.then()`, không nằm đồng bộ ở đầu effect).
  useEffect(() => {
    if (!ngay) return;
    layDanhSachMaCongTyTaiNgay(ngay, h).then((r) => {
      if (isLoi(r)) {
        setMacHopLeTaiNgay(null);
        return;
      }
      const tap = new Set(r.danh_sach.map((d) => d.ma));
      setMacHopLeTaiNgay(tap);
      if (ma && !tap.has(ma)) {
        setMa("");
        setGia(null);
        setLoi(null);
        setXuHuong(null);
      }
    });
  }, [ngay, h, ma]);

  return (
    <div className="flex flex-col gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-fg">
          {t.trendsPage.title}
        </h1>
        <p className="text-sm text-muted">
          {t.trendsPage.subtitle}
        </p>
      </div>

      <div className="flex flex-wrap items-end gap-3 rounded-xl border border-border bg-card p-3">
        <CompactSelect
          nhan={t.filterBar.exchange}
          tuy_chon={SAN_TUY_CHON}
          gia_tri={san}
          hienThi={(v) => (v === "Tất cả" ? t.common.all : v)}
          onChange={(sanMoi) => {
            setSan(sanMoi);
            // Đổi sàn thì danh sách mã bên dưới cũng đổi theo — bỏ chọn mã cũ (có thể không còn thuộc
            // sàn vừa chọn) kèm xoá luôn dữ liệu đã tải của mã đó, thay vì để biểu đồ hiện kết quả của
            // một mã đã rớt khỏi bộ lọc.
            setMa("");
            setGia(null);
            setLoi(null);
            setXuHuong(null);
          }}
        />
        <CompactSelect
          nhan={t.filterBar.sector}
          tuy_chon={NGANH_TUY_CHON}
          gia_tri={nganh}
          hienThi={nhanNganh}
          onChange={(nganhMoi) => {
            setNganh(nganhMoi);
            // Cùng lý do với đổi sàn — mã đang chọn có thể không còn thuộc ngành vừa lọc.
            setMa("");
            setGia(null);
            setLoi(null);
            setXuHuong(null);
          }}
        />
        <div className="w-60">
          <CompanyCombobox
            san={san === "Tất cả" ? null : san}
            nganh={nganh === "Tất cả" ? null : nganh}
            macHopLe={macHopLeTaiNgay}
            gia_tri={ma || null}
            onChange={(maMoi) => {
              if (maMoi) setMa(maMoi);
            }}
            nhan={t.filterBar.ticker}
            batBuocChon
            ghiChu={t.filterBar.tickerFilteredByDate}
          />
        </div>
        <CompactSelect
          nhan={t.filterBar.timeframe}
          tuy_chon={H_HOP_LE}
          gia_tri={h}
          onChange={setH}
          hienThi={(v) => nhanKhungThoiGian[v]}
        />
        <PopoverCalendarTrigger
          ngayHopLe={ngayHopLe}
          gia_tri={ngay}
          onChange={setNgay}
          nhan={t.filterBar.date}
          trongRong={t.filterBar.chooseDate}
        />
      </div>

      <div className="rounded-xl border border-border bg-card p-4">
        <p className="mb-3 flex flex-wrap items-center gap-1.5 text-sm text-muted">
          {t.trendsPage.priceChartOf}
          {ma && <TickerLogo ma={ma} size={18} />}
          <strong className="font-semibold text-fg">{ma || "…"}</strong> · {t.trendsPage.scrollHint}
        </p>
        <div className="h-80 w-full">
          {gia && gia.gia.length > 0 ? (
            <CandlestickChart data={gia.gia} />
          ) : ma && !loi ? (
            <LoadingState gonGang tieuDe={t.trendsPage.loadingPriceTitle} moTa={t.trendsPage.loadingPriceSub(ma)} />
          ) : (
            <p className="text-sm text-muted">{ma ? loi : t.trendsPage.chooseTickerToView}</p>
          )}
        </div>
      </div>

      {ma && !xuHuong && !loiXuHuong && (
        <LoadingState tieuDe={t.trendsPage.loadingForecastTitle} moTa={t.trendsPage.loadingForecastSub(ma)} />
      )}

      {ma && loiXuHuong && <p className="text-sm text-down">{loiXuHuong}</p>}

      {xuHuong && (
        <div className="rounded-xl border border-border bg-card p-4">
          <div className="mb-4 flex items-center justify-between gap-3">
            <div>
              <p className="flex items-center gap-1.5 text-sm font-semibold text-fg">
                <TickerLogo ma={xuHuong.ma} size={18} />
                {t.trendsPage.forecastOf(xuHuong.ma)}
              </p>
              <p className="text-xs text-muted">
                {t.trendsPage.dataDate(xuHuong.ngay_du_lieu, xuHuong.hang)}
              </p>
            </div>
            <span className="flex items-center gap-1.5 rounded-full bg-card-elevated px-3 py-1.5 text-sm font-medium">
              <TrendBadge diem={xuHuong.diem_xu_huong} />
            </span>
          </div>
          <div className="flex flex-col gap-3">
            <HangXacSuat
              nhan={t.trendsPage.probUp}
              gia_tri={xuHuong.p_tang}
              mau="up"
            />
            <HangXacSuat
              nhan={t.trendsPage.probFlat}
              gia_tri={xuHuong.p_ngang}
              mau="muted"
            />
            <HangXacSuat
              nhan={t.trendsPage.probDown}
              gia_tri={xuHuong.p_giam}
              mau="down"
            />
          </div>
          <p className="mt-4 text-xs text-muted">
            {t.trendsPage.estimateDisclaimer}
          </p>
        </div>
      )}
    </div>
  );
}
