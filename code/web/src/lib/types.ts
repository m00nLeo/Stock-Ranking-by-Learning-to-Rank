// Kiểu dữ liệu khớp hợp đồng JSON của backend (`vnrank/api/app.py`, bọc `read_functions.py`).
// Mọi hàm đọc có thể trả lỗi dạng { loi: string } thay vì dữ liệu thành công — xem `isLoi`.

export type Loi = { loi: string };

export function isLoi(x: unknown): x is Loi {
  return !!x && typeof x === "object" && "loi" in (x as Record<string, unknown>);
}

export type Meta = {
  phien_ban: string;
  ma_bam: string;
  tu_ngay: string;
  den_ngay: string;
  nguon_du_lieu: string;
  canh_bao: string;
};

export type XepHangRow = {
  hang: number;
  ma: string;
  san: string;
  diem_xep_hang: number;
  diem_xu_huong: number;
  nganh?: string;
  cong_ty?: string;
};

export type XepHang = {
  ngay_du_lieu: string;
  h: number;
  K: number;
  cau_hinh: string;
  ma_bam: string;
  danh_sach: XepHangRow[];
};

export type XuHuong = {
  ngay_du_lieu: string;
  ma: string;
  h: number;
  ma_bam: string;
  p_tang: number;
  p_ngang: number;
  p_giam: number;
  diem_xu_huong: number;
  hang: number;
};

export type KetQuaRow = {
  cau_hinh: string;
  rank_ic: number;
  precision_at_k: number;
  loi_suat_nam_hoa_rong: number;
  sharpe_rong: number;
  mdd: number;
  turnover: number;
};

export type KetQua = {
  h: number;
  K: number;
  muc_chi_phi: string;
  tu_ngay: string;
  den_ngay: string;
  ma_bam: string;
  bang: KetQuaRow[];
};

export type DanhSachMa = {
  san: string | null;
  nganh: string | null;
  so_luong: number;
  ma: string[];
};

// `nganh` chỉ có ở `/danh_sach_ma_cong_ty` (không có ở `/danh_sach_ma_cong_ty_tai_ngay`), nên để
// tùy chọn — cùng một type `MaCongTy` dùng chung cho cả hai, không ép dữ liệu giả cho nơi không có.
export type MaCongTy = { ma: string; cong_ty: string; nganh?: string };

export type DanhSachMaCongTy = {
  san: string | null;
  nganh: string | null;
  so_luong: number;
  danh_sach: MaCongTy[];
};

export type DanhSachMaCongTyTaiNgay = {
  ngay_du_lieu: string;
  h: number;
  ma_bam: string;
  so_luong: number;
  danh_sach: MaCongTy[];
};

export type NgayHopLe = { h: number; ngay: string[] };

export type GiaDiem = { t: string; close: number; open?: number; high?: number; low?: number; volume?: number };
export type Gia = { ma: string; gia: GiaDiem[] };

export type ChatbotTraLoi = { tra_loi: string; roi_ve_bang_mau: boolean };

export const H_HOP_LE = [5, 10, 21] as const;
export const K_HOP_LE = [5, 10, 20] as const;
export const MUC_CHI_PHI_HOP_LE = ["thấp", "cơ sở", "cao"] as const;
export const NGANH_HOP_LE = [
  "Bất động sản",
  "Chăm sóc sức khỏe",
  "Công nghệ thông tin",
  "Công nghiệp",
  "Dịch vụ truyền thông",
  "Nguyên vật liệu",
  "Năng lượng",
  "Tiêu dùng không thiết yếu",
  "Tiện ích",
  "Tài chính",
  "Thiết yếu",
] as const;
