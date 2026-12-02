"use client";

import { Calendar, ListChecks, Trophy } from "lucide-react";
import { useEffect, useState } from "react";

import { TickerLogo } from "@/components/TickerLogo";
import { useNgonNgu } from "@/components/shell/LanguageContext";
import { layDanhSachMa } from "@/lib/api";
import { useFinalBenchmark } from "@/lib/hooks/useFinalBenchmark";
import { isLoi } from "@/lib/types";

import { StatCard } from "./StatCard";

export function StatCardRow() {
  const { t } = useNgonNgu();
  const { ketQua } = useFinalBenchmark(5, 5);
  const [soMaTheoDoi, setSoMaTheoDoi] = useState<number | null>(null);

  useEffect(() => {
    layDanhSachMa().then((r) => {
      if (!isLoi(r)) setSoMaTheoDoi(r.so_luong);
    });
  }, []);

  const dan_dau = ketQua?.danh_sach[0];

  return (
    <div className="flex flex-wrap gap-3">
      <StatCard
        icon={Trophy}
        label={t.statCards.topTicker}
        value={
          dan_dau ? (
            <span className="flex items-center gap-2">
              <TickerLogo ma={dan_dau.ma} size={20} />
              {dan_dau.ma}
            </span>
          ) : (
            t.common.none
          )
        }
        sub={dan_dau ? t.statCards.rankScoreSub(dan_dau.diem_xep_hang.toFixed(4)) : undefined}
        tone="up"
      />
      <StatCard icon={ListChecks} label={t.statCards.watchedCount} value={soMaTheoDoi ?? t.common.none} sub={t.statCards.watchedSub} />
      <StatCard
        icon={Calendar}
        label={t.statCards.lastUpdate}
        value={ketQua?.ngay_du_lieu ?? t.common.none}
        sub={t.statCards.lastUpdateSub}
        tone="amber"
      />
    </div>
  );
}
