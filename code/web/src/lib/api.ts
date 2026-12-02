// Lớp gọi API mỏng — mọi hàm fetch thẳng tới backend FastAPI (NEXT_PUBLIC_API_BASE_URL), chạy
// trong trình duyệt (client component). Backend có thể "ngủ" (free-tier Render.com Web Service) nên
// mọi lệnh gọi nên hiển thị trạng thái đang tải; lần gọi đầu có thể mất vài chục giây để máy chủ
// thức dậy — xem `huong_dan_deploy.md`.

import type {
  ChatbotTraLoi,
  DanhSachMa,
  DanhSachMaCongTy,
  DanhSachMaCongTyTaiNgay,
  Gia,
  KetQua,
  Loi,
  Meta,
  NgayHopLe,
  XepHang,
  XuHuong,
} from "./types";

const BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

async function layJson<T>(
  duong_dan: string,
  params?: Record<string, string>,
): Promise<T | Loi> {
  const url = new URL(duong_dan, BASE_URL);
  if (params) {
    for (const [k, v] of Object.entries(params)) url.searchParams.set(k, v);
  }
  const res = await fetch(url.toString());
  if (!res.ok) {
    return {
      loi: `Lỗi kết nối backend (HTTP ${res.status}) — máy chủ có thể đang khởi động lại, thử lại sau.`,
    };
  }
  return res.json();
}

export function layMeta() {
  return layJson<Meta>("/meta");
}

export function layXepHang(ngay: string, h: number, K: number) {
  return layJson<XepHang>("/xep_hang", { ngay, h: String(h), K: String(K) });
}

export function layXuHuong(ma: string, ngay: string, h: number) {
  return layJson<XuHuong>("/xu_huong", { ma, ngay, h: String(h) });
}

export function layKetQua(h: number, K: number, muc_chi_phi: string) {
  return layJson<KetQua>("/ket_qua", {
    h: String(h),
    K: String(K),
    muc_chi_phi,
  });
}

export function layDanhSachMa(san?: string | null, nganh?: string | null) {
  const params: Record<string, string> = {};
  if (san) params.san = san;
  if (nganh) params.nganh = nganh;
  return layJson<DanhSachMa>("/danh_sach_ma", params);
}

export function layDanhSachMaCongTy(
  san?: string | null,
  nganh?: string | null,
) {
  const params: Record<string, string> = {};
  if (san) params.san = san;
  if (nganh) params.nganh = nganh;
  return layJson<DanhSachMaCongTy>("/danh_sach_ma_cong_ty", params);
}

export function layDanhSachMaCongTyTaiNgay(ngay: string, h: number) {
  return layJson<DanhSachMaCongTyTaiNgay>("/danh_sach_ma_cong_ty_tai_ngay", {
    ngay,
    h: String(h),
  });
}

export function layNgayHopLe(h: number) {
  return layJson<NgayHopLe>("/ngay_hop_le", { h: String(h) });
}

export function layGia(ma: string) {
  return layJson<Gia>("/gia", { ma });
}

export async function guiChatbot(cau_hoi: string, ngon_ngu: "vi" | "en" = "vi"): Promise<ChatbotTraLoi> {
  const res = await fetch(new URL("/chatbot", BASE_URL).toString(), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cau_hoi, ngon_ngu }),
  });
  if (!res.ok) {
    return {
      tra_loi: `Lỗi kết nối backend (HTTP ${res.status}) — máy chủ có thể đang khởi động lại, thử lại sau.`,
      roi_ve_bang_mau: false,
    };
  }
  return res.json();
}
